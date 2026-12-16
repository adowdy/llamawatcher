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
