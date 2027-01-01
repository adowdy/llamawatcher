package runtimes

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

func buildTestZip(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, content := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestManagerInstallWithCudartAndDelete(t *testing.T) {
	if runtime.GOOS != "windows" {
		// Force Windows naming in mock or match host binary name dynamically.
	}
	adapter, _ := config.ResolveEngine(config.EngineLlamaCpp)
	binName := adapter.DefaultBinary()

	primaryZip := buildTestZip(t, map[string]string{
		"build/bin/" + binName:     "server-bin",
		"build/bin/ggml-cuda.dll":  "ggml-cuda",
		"build/bin/llama.dll":      "llama-core",
	})
	cudartZip := buildTestZip(t, map[string]string{
		"cudart64_12.dll": "cudart",
		"cublas64_12.dll": "cublas",
	})

	osTok, archTok, ext := platformAssetTokens(runtime.GOOS, runtime.GOARCH)
	if osTok == "" || ext != ".zip" {
		// On non-Windows hosts test zip extraction directly and test Windows platform via Hardware override only if .zip.
		osTok, archTok, ext = "win", "x64", ".zip"
	}
	primaryName := "llama-b13355-bin-" + osTok + "-cuda-12.4-" + archTok + ext
	cudartName := "cudart-llama-bin-" + osTok + "-cuda-12.4-" + archTok + ext

	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/ggml-org/llama.cpp/releases":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{
					"tag_name": "b13355",
					"draft":    false,
					"assets": []map[string]any{
						{"name": primaryName, "browser_download_url": srv.URL + "/dl/primary", "size": len(primaryZip)},
						{"name": cudartName, "browser_download_url": srv.URL + "/dl/cudart", "size": len(cudartZip)},
					},
				},
			})
		case "/dl/primary":
			_, _ = w.Write(primaryZip)
		case "/dl/cudart":
			_, _ = w.Write(cudartZip)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	runtimesDir := filepath.Join(t.TempDir(), "runtimes")
	mgr := NewManager(func() string { return runtimesDir })
	mgr.RegisterProvider(&LlamaCppProvider{APIBaseURL: srv.URL})
	mgr.mu.Lock()
	mgr.hwCached = HardwareProfile{
		OS:            "windows",
		Arch:          "amd64",
		PrimaryVendor: "nvidia",
		PrimaryGPU:    "NVIDIA GeForce RTX 5090",
		CUDAVersion:   "13.4",
		CUDAMajor:     13,
		CUDAMinor:     4,
	}
	mgr.hwCachedAt = time.Now()
	mgr.mu.Unlock()

	job, err := mgr.StartInstall(config.EngineLlamaCpp, "")
	if err != nil {
		t.Fatalf("StartInstall: %v", err)
	}
	if job.Status != "running" && job.Status != "completed" {
		t.Fatalf("unexpected initial job status: %+v", job)
	}

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		cur := mgr.GetJob()
		if cur != nil && cur.Status != "running" {
			job = cur
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if job.Status != "completed" {
		t.Fatalf("expected completed install job, got %+v", job)
	}

	// Verify server binary and companion cudart DLLs sit in the same runtime dir.
	if runtime.GOOS == "windows" {
		for _, wantFile := range []string{binName, "ggml-cuda.dll", "cudart64_12.dll", "cublas64_12.dll", manifestFileName} {
			if _, err := os.Stat(filepath.Join(job.InstalledPath, wantFile)); err != nil {
				t.Fatalf("expected %s in %s: %v", wantFile, job.InstalledPath, err)
			}
		}
		installed := mgr.ListInstalled(config.EngineLlamaCpp)
		if len(installed) != 1 || !installed[0].Managed || installed[0].CUDAVersion != "12.4" {
			t.Fatalf("unexpected ListInstalled: %+v", installed)
		}
		if pref := mgr.PreferredRuntimeDir(config.EngineLlamaCpp); pref != job.InstalledPath {
			t.Fatalf("PreferredRuntimeDir = %q, want %q", pref, job.InstalledPath)
		}

		// Refuse deleting active runtime, allow deleting inactive runtime.
		if err := mgr.DeleteInstalled(installed[0].ID, installed[0].Path); err == nil {
			t.Fatal("expected error deleting active runtime")
		}
		if err := mgr.DeleteInstalled(installed[0].ID, ""); err != nil {
			t.Fatalf("DeleteInstalled: %v", err)
		}
		if len(mgr.ListInstalled(config.EngineLlamaCpp)) != 0 {
			t.Fatal("expected 0 installed runtimes after delete")
		}
	}
}

func TestManagerBasaltEngineDirInstallAndDiscover(t *testing.T) {
	adapter, _ := config.ResolveEngine(config.EngineBasalt)
	binName := adapter.DefaultBinary()

	basaltZip := buildTestZip(t, map[string]string{
		"bin/" + binName: "basalt-bin",
	})

	osTok, archTok, ext := basaltPlatformTokens(runtime.GOOS, runtime.GOARCH)
	if osTok == "" || ext != ".zip" {
		osTok, archTok, ext = "windows", "x64", ".zip"
	}
	assetName := "basalt-v0.8.0-" + osTok + "-" + archTok + ext

	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/jesdga95/basalt/releases":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{
					"tag_name": "v0.8.0",
					"draft":    false,
					"assets": []map[string]any{
						{"name": assetName, "browser_download_url": srv.URL + "/dl/basalt", "size": len(basaltZip)},
					},
				},
			})
		case "/dl/basalt":
			_, _ = w.Write(basaltZip)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	baseRoot := filepath.Join(t.TempDir(), "runtimes")
	basaltRoot := filepath.Join(baseRoot, "basalt")
	mgr := NewManager(func() string { return baseRoot })
	mgr.SetEngineRuntimesDirFunc(func(eng string) string {
		if eng == config.EngineBasalt {
			return basaltRoot
		}
		return baseRoot
	})
	mgr.RegisterProvider(&BasaltProvider{APIBaseURL: srv.URL})
	mgr.mu.Lock()
	mgr.hwCached = HardwareProfile{
		OS:            "windows",
		Arch:          "amd64",
		PrimaryVendor: "nvidia",
		PrimaryGPU:    "NVIDIA GeForce RTX 5090",
		HasBlackwell:  true,
	}
	mgr.hwCachedAt = time.Now()
	mgr.mu.Unlock()

	job, err := mgr.StartInstall(config.EngineBasalt, "")
	if err != nil {
		t.Fatalf("StartInstall(basalt): %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		cur := mgr.GetJob()
		if cur != nil && cur.Status != "running" {
			job = cur
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if job.Status != "completed" {
		t.Fatalf("expected completed Basalt install job, got %+v", job)
	}

	if runtime.GOOS == "windows" {
		if filepath.Dir(job.InstalledPath) != basaltRoot {
			t.Fatalf("expected Basalt installed inside %q, got %q", basaltRoot, job.InstalledPath)
		}
		if _, err := os.Stat(filepath.Join(job.InstalledPath, binName)); err != nil {
			t.Fatalf("expected %s inside %s: %v", binName, job.InstalledPath, err)
		}
		basaltList := mgr.ListInstalled(config.EngineBasalt)
		if len(basaltList) != 1 || basaltList[0].Engine != config.EngineBasalt {
			t.Fatalf("unexpected Basalt ListInstalled: %+v", basaltList)
		}
		if pref := mgr.PreferredRuntimeDir(config.EngineBasalt); pref != job.InstalledPath {
			t.Fatalf("PreferredRuntimeDir(basalt) = %q, want %q", pref, job.InstalledPath)
		}
		if found, ok := mgr.FindInstalledByID(basaltList[0].ID); !ok || found.Path != job.InstalledPath {
			t.Fatalf("FindInstalledByID failed: %+v, ok=%v", found, ok)
		}
		if err := mgr.DeleteInstalled(basaltList[0].ID, ""); err != nil {
			t.Fatalf("DeleteInstalled(basalt): %v", err)
		}
		if len(mgr.ListInstalled(config.EngineBasalt)) != 0 {
			t.Fatal("expected 0 Basalt runtimes after delete")
		}
	}
}

func TestBasaltInstallReusesLocalCUDA13DLLs(t *testing.T) {
	baseRoot := t.TempDir()
	llamaDir := filepath.Join(baseRoot, "llama-b13385-win-cuda-13.5-x64")
	if err := os.MkdirAll(llamaDir, 0o755); err != nil {
		t.Fatal(err)
	}
	llamaAdapter, _ := config.ResolveEngine(config.EngineLlamaCpp)
	if err := os.WriteFile(filepath.Join(llamaDir, llamaAdapter.DefaultBinary()), []byte("llama"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, dll := range requiredCUDA13DLLs {
		if err := os.WriteFile(filepath.Join(llamaDir, dll), []byte("dll-"+dll), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	basaltAdapter, _ := config.ResolveEngine(config.EngineBasalt)
	basaltBin := basaltAdapter.DefaultBinary()
	basaltZip := buildTestZip(t, map[string]string{
		basaltBin: "basalt-exe",
	})

	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/jesdga95/basalt/releases":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{
					"tag_name": "v0.8.0",
					"draft":    false,
					"assets": []map[string]any{
						{"name": "basalt-v0.8.0-windows-x64.zip", "browser_download_url": srv.URL + "/dl/basalt", "size": len(basaltZip)},
					},
				},
			})
		case "/dl/basalt":
			_, _ = w.Write(basaltZip)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	basaltRoot := filepath.Join(baseRoot, "basalt")
	mgr := NewManager(func() string { return baseRoot })
	mgr.SetEngineRuntimesDirFunc(func(eng string) string {
		if eng == config.EngineBasalt {
			return basaltRoot
		}
		return baseRoot
	})
	mgr.RegisterProvider(&BasaltProvider{APIBaseURL: srv.URL})
	mgr.mu.Lock()
	mgr.hwCached = HardwareProfile{OS: "windows", Arch: "amd64", PrimaryVendor: "nvidia", HasBlackwell: true}
	mgr.hwCachedAt = time.Now()
	mgr.mu.Unlock()

	job, err := mgr.StartInstall(config.EngineBasalt, "")
	if err != nil {
		t.Fatalf("StartInstall: %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		cur := mgr.GetJob()
		if cur != nil && cur.Status != "running" {
			job = cur
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if job.Status != "completed" {
		t.Fatalf("expected completed job, got %+v", job)
	}
	for _, dll := range requiredCUDA13DLLs {
		if !fileExistsNonDir(filepath.Join(job.InstalledPath, dll)) {
			t.Fatalf("expected copied DLL %s in %s", dll, job.InstalledPath)
		}
	}
	manData, err := os.ReadFile(filepath.Join(job.InstalledPath, manifestFileName))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(manData, []byte("local-cuda-13-dlls")) {
		t.Fatalf("expected local-cuda-13-dlls in manifest, got %s", string(manData))
	}
}

func TestBasaltInstallDownloadsCUDA13Companion(t *testing.T) {
	baseRoot := t.TempDir()
	basaltRoot := filepath.Join(baseRoot, "basalt")

	basaltAdapter, _ := config.ResolveEngine(config.EngineBasalt)
	basaltBin := basaltAdapter.DefaultBinary()
	basaltZip := buildTestZip(t, map[string]string{
		basaltBin: "basalt-exe",
	})
	cudartZip := buildTestZip(t, map[string]string{
		"cublas64_13.dll":   "cublas",
		"cublasLt64_13.dll": "cublasLt",
		"cudart64_13.dll":   "cudart",
	})

	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/jesdga95/basalt/releases":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{
					"tag_name": "v0.8.0",
					"draft":    false,
					"assets": []map[string]any{
						{"name": "basalt-v0.8.0-windows-x64.zip", "browser_download_url": srv.URL + "/dl/basalt", "size": len(basaltZip)},
					},
				},
			})
		case "/repos/ggml-org/llama.cpp/releases":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{
					"tag_name": "b13385",
					"draft":    false,
					"assets": []map[string]any{
						{"name": "llama-b13385-bin-win-cuda-13.5-x64.zip", "browser_download_url": srv.URL + "/dl/llama", "size": 100},
						{"name": "cudart-llama-bin-win-cuda-13.5-x64.zip", "browser_download_url": srv.URL + "/dl/cudart13", "size": len(cudartZip)},
					},
				},
			})
		case "/dl/basalt":
			_, _ = w.Write(basaltZip)
		case "/dl/cudart13":
			_, _ = w.Write(cudartZip)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	mgr := NewManager(func() string { return baseRoot })
	mgr.SetEngineRuntimesDirFunc(func(eng string) string {
		if eng == config.EngineBasalt {
			return basaltRoot
		}
		return baseRoot
	})
	mgr.RegisterProvider(&BasaltProvider{APIBaseURL: srv.URL})
	mgr.RegisterProvider(&LlamaCppProvider{APIBaseURL: srv.URL})
	mgr.mu.Lock()
	mgr.hwCached = HardwareProfile{OS: "windows", Arch: "amd64", PrimaryVendor: "nvidia", HasBlackwell: true}
	mgr.hwCachedAt = time.Now()
	mgr.mu.Unlock()

	job, err := mgr.StartInstall(config.EngineBasalt, "")
	if err != nil {
		t.Fatalf("StartInstall: %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		cur := mgr.GetJob()
		if cur != nil && cur.Status != "running" {
			job = cur
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if job.Status != "completed" {
		t.Fatalf("expected completed job, got %+v", job)
	}
	for _, dll := range requiredCUDA13DLLs {
		if !fileExistsNonDir(filepath.Join(job.InstalledPath, dll)) {
			t.Fatalf("expected downloaded companion DLL %s in %s", dll, job.InstalledPath)
		}
	}
}

func TestBasaltInstallPreservesServeTreeAndBundlesDLLsInBin(t *testing.T) {
	baseRoot := t.TempDir()
	basaltRoot := filepath.Join(baseRoot, "basalt")
	llamaDir := filepath.Join(baseRoot, "llama-b13385-win-cuda-13.5-x64")
	if err := os.MkdirAll(llamaDir, 0o755); err != nil {
		t.Fatal(err)
	}
	llamaAdapter, _ := config.ResolveEngine(config.EngineLlamaCpp)
	if err := os.WriteFile(filepath.Join(llamaDir, llamaAdapter.DefaultBinary()), []byte("llama"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, dll := range requiredCUDA13DLLs {
		if err := os.WriteFile(filepath.Join(llamaDir, dll), []byte("dll-"+dll), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	basaltAdapter, _ := config.ResolveEngine(config.EngineBasalt)
	basaltBin := basaltAdapter.DefaultBinary()
	basaltZip := buildTestZip(t, map[string]string{
		"basalt-v0.8.0-windows-x64/bin/" + basaltBin:  "basalt-exe",
		"basalt-v0.8.0-windows-x64/serve/doctor.py":  "print('ok')",
		"basalt-v0.8.0-windows-x64/pyproject.toml":   "[project]\nname='basalt'",
		"basalt-v0.8.0-windows-x64/uv.lock":          "version = 1",
	})

	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/jesdga95/basalt/releases":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{
					"tag_name": "v0.8.0",
					"draft":    false,
					"assets": []map[string]any{
						{"name": "basalt-v0.8.0-windows-x64.zip", "browser_download_url": srv.URL + "/dl/basalt", "size": len(basaltZip)},
					},
				},
			})
		case "/dl/basalt":
			_, _ = w.Write(basaltZip)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	mgr := NewManager(func() string { return baseRoot })
	mgr.SetEngineRuntimesDirFunc(func(eng string) string {
		if eng == config.EngineBasalt {
			return basaltRoot
		}
		return baseRoot
	})
	mgr.RegisterProvider(&BasaltProvider{APIBaseURL: srv.URL})
	mgr.mu.Lock()
	mgr.hwCached = HardwareProfile{OS: "windows", Arch: "amd64", PrimaryVendor: "nvidia", HasBlackwell: true}
	mgr.hwCachedAt = time.Now()
	mgr.mu.Unlock()

	job, err := mgr.StartInstall(config.EngineBasalt, "")
	if err != nil {
		t.Fatalf("StartInstall: %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		cur := mgr.GetJob()
		if cur != nil && cur.Status != "running" {
			job = cur
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if job.Status != "completed" {
		t.Fatalf("expected completed job, got %+v", job)
	}
	for _, rel := range []string{
		filepath.Join("bin", basaltBin),
		filepath.Join("serve", "doctor.py"),
		"pyproject.toml",
		"uv.lock",
		filepath.Join("bin", "cublas64_13.dll"),
		filepath.Join("bin", "cublasLt64_13.dll"),
		filepath.Join("bin", "cudart64_13.dll"),
	} {
		if !fileExistsNonDir(filepath.Join(job.InstalledPath, rel)) {
			t.Fatalf("expected %s inside %s", rel, job.InstalledPath)
		}
	}
	installed := mgr.ListInstalled(config.EngineBasalt)
	if len(installed) != 1 || installed[0].Path != job.InstalledPath {
		t.Fatalf("expected ListInstalled to discover nested bin basalt runtime, got %+v", installed)
	}
	if installed[0].Tag != "v0.8.0" || installed[0].VariantID != "v0.8.0-windows-x64" || !strings.Contains(installed[0].Label, "Blackwell") {
		t.Fatalf("expected version/variant/label persisted in manifest, got %+v", installed[0])
	}
}

func TestListInstalledScansExtraRuntimesDirs(t *testing.T) {
	tmp := t.TempDir()
	primary := filepath.Join(tmp, "rt-primary")
	extra := filepath.Join(tmp, "rt-extra")
	extraLlama := filepath.Join(extra, "llama-b14000")
	extraBasalt := filepath.Join(extra, "basalt", "basalt-v0.10.2")
	for _, d := range []string{primary, extraLlama, filepath.Join(extraBasalt, "bin")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	llamaAdapter, _ := config.ResolveEngine(config.EngineLlamaCpp)
	basaltAdapter, _ := config.ResolveEngine(config.EngineBasalt)
	if err := os.WriteFile(filepath.Join(extraLlama, llamaAdapter.DefaultBinary()), []byte("llama"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(extraBasalt, "bin", basaltAdapter.DefaultBinary()), []byte("basalt"), 0o755); err != nil {
		t.Fatal(err)
	}

	mgr := NewManager(func() string { return primary })
	mgr.SetExtraRuntimesDirsFunc(func() []string { return []string{extra} })

	all := mgr.ListInstalled("")
	if len(all) != 2 {
		t.Fatalf("expected 2 runtimes across extra folder, got %d: %+v", len(all), all)
	}
	if got := mgr.PreferredRuntimeDir(config.EngineLlamaCpp); got != extraLlama {
		t.Fatalf("PreferredRuntimeDir(llama.cpp) = %q, want %q", got, extraLlama)
	}
	if got := mgr.PreferredRuntimeDir(config.EngineBasalt); got != extraBasalt {
		t.Fatalf("PreferredRuntimeDir(basalt) = %q, want %q", got, extraBasalt)
	}
	if rt, ok := mgr.FindInstalledByID("basalt-v0.10.2"); !ok || rt.Path != extraBasalt {
		t.Fatalf("FindInstalledByID(basalt-v0.10.2) = %+v, %v", rt, ok)
	}
}

func TestListInstalledDeduplicatesDirectBasaltAndStrataBinSubdirs(t *testing.T) {
	tmp := t.TempDir()
	enginesRoot := filepath.Join(tmp, "engines")
	llamaBuild := filepath.Join(enginesRoot, "llama-b13385-win-cuda-13.5-x64")
	basaltBuild := filepath.Join(tmp, "basalt-v0.12.0")
	strataBuild := filepath.Join(tmp, "strata-v0.2.45")
	for _, d := range []string{
		llamaBuild,
		filepath.Join(basaltBuild, "bin"),
		filepath.Join(strataBuild, "bin"),
	} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	llamaAdapter, _ := config.ResolveEngine(config.EngineLlamaCpp)
	basaltAdapter, _ := config.ResolveEngine(config.EngineBasalt)
	strataAdapter, _ := config.ResolveEngine(config.EngineStrata)

	if err := os.WriteFile(filepath.Join(llamaBuild, llamaAdapter.DefaultBinary()), []byte("llama"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(basaltBuild, "bin", basaltAdapter.DefaultBinary()), []byte("basalt"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(strataBuild, "strata.py"), []byte("# strata"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(strataBuild, "bin", strataAdapter.DefaultBinary()), []byte("strata"), 0o755); err != nil {
		t.Fatal(err)
	}

	mgr := NewManager(func() string { return enginesRoot })
	mgr.SetEngineRuntimesDirFunc(func(eng string) string {
		switch eng {
		case config.EngineBasalt:
			return basaltBuild
		case config.EngineStrata:
			return strataBuild
		default:
			return enginesRoot
		}
	})

	all := mgr.ListInstalled("")
	if len(all) != 3 {
		t.Fatalf("expected exactly 3 deduplicated engine entries (no duplicate bin/ entries), got %d: %+v", len(all), all)
	}
	ids := map[string]bool{}
	for _, rt := range all {
		if rt.ID == "bin" || strings.HasPrefix(rt.ID, "_root") {
			t.Fatalf("expected clean build-folder ID instead of %q: %+v", rt.ID, rt)
		}
		ids[rt.ID] = true
	}
	for _, want := range []string{"llama-b13385-win-cuda-13.5-x64", "basalt-v0.12.0", "strata-v0.2.45"} {
		if !ids[want] {
			t.Fatalf("missing expected engine %q in %+v", want, all)
		}
	}
}
