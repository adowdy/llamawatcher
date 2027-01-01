package models

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

func TestParseHFInput(t *testing.T) {
	tests := []struct {
		raw      string
		wantRepo string
		wantRev  string
		wantFile string
		wantErr  bool
	}{
		{"Qwen/Qwen2.5-0.5B-Instruct-GGUF", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "main", "", false},
		{"https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF", "unsloth/Qwen3-30B-A3B-GGUF", "main", "", false},
		{"https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/blob/main/Q4_K_M/model-00001-of-00002.gguf?download=true", "unsloth/Qwen3-30B-A3B-GGUF", "main", "Q4_K_M/model-00001-of-00002.gguf", false},
		{"https://huggingface.co/org/repo/resolve/v1.0/weights.basalt", "org/repo", "v1.0", "weights.basalt", false},
		{"invalid", "", "", "", true},
	}
	for _, tc := range tests {
		repo, rev, file, err := ParseHFInput(tc.raw)
		if (err != nil) != tc.wantErr {
			t.Fatalf("ParseHFInput(%q) err=%v wantErr=%v", tc.raw, err, tc.wantErr)
		}
		if !tc.wantErr && (repo != tc.wantRepo || rev != tc.wantRev || file != tc.wantFile) {
			t.Fatalf("ParseHFInput(%q) = (%q,%q,%q), want (%q,%q,%q)", tc.raw, repo, rev, file, tc.wantRepo, tc.wantRev, tc.wantFile)
		}
	}
}

func TestBrowseDownloadResumeAndDelete(t *testing.T) {
	payload1 := "0123456789ABCDEF"
	payload2 := "SHARD2_DATA"
	mmprojData := "MMPROJ"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/org/qwen-test/tree/main":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{"type": "file", "path": "README.md", "size": 100},
				{"type": "file", "path": "Q4_K_M/qwen-Q4_K_M-00001-of-00002.gguf", "size": len(payload1)},
				{"type": "file", "path": "Q4_K_M/qwen-Q4_K_M-00002-of-00002.gguf", "size": len(payload2)},
				{"type": "file", "path": "mmproj-BF16.gguf", "size": len(mmprojData)},
				{"type": "file", "path": "qwen.basalt", "size": 7},
				{"type": "file", "path": "Qwen4-35B-A3B-Compact.strata", "size": 9},
			})
		case "/org/qwen-test/resolve/main/Q4_K_M/qwen-Q4_K_M-00001-of-00002.gguf":
			if rng := r.Header.Get("Range"); strings.HasPrefix(rng, "bytes=") {
				off, _ := strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(rng, "bytes="), "-"))
				w.WriteHeader(http.StatusPartialContent)
				_, _ = w.Write([]byte(payload1[off:]))
				return
			}
			_, _ = w.Write([]byte(payload1))
		case "/org/qwen-test/resolve/main/Q4_K_M/qwen-Q4_K_M-00002-of-00002.gguf":
			_, _ = w.Write([]byte(payload2))
		case "/org/qwen-test/resolve/main/mmproj-BF16.gguf":
			_, _ = w.Write([]byte(mmprojData))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	modelsDir := filepath.Join(t.TempDir(), "models")
	mgr := NewManager(func() string { return modelsDir })
	mgr.APIBaseURL = srv.URL
	mgr.DownloadBaseURL = srv.URL

	listing, err := mgr.BrowseRepo(context.Background(), "org/qwen-test")
	if err != nil {
		t.Fatalf("BrowseRepo: %v", err)
	}
	if len(listing.Models) != 3 || len(listing.MMProjFiles) != 1 {
		t.Fatalf("unexpected listing: models=%+v mmproj=%+v", listing.Models, listing.MMProjFiles)
	}
	var splitEntry *HFModelEntry
	var basaltEntry *HFModelEntry
	var strataEntry *HFModelEntry
	for i := range listing.Models {
		if listing.Models[i].ShardCount == 2 {
			splitEntry = &listing.Models[i]
		}
		if listing.Models[i].Engine == config.EngineBasalt {
			basaltEntry = &listing.Models[i]
		}
		if listing.Models[i].Engine == config.EngineStrata {
			strataEntry = &listing.Models[i]
		}
	}
	if splitEntry == nil || basaltEntry == nil || strataEntry == nil {
		t.Fatalf("expected split gguf, basalt, and strata entries, got %+v", listing.Models)
	}
	if strataEntry.Quant != "COMPACT" {
		t.Fatalf("expected strata quant COMPACT, got %q", strataEntry.Quant)
	}

	// Pre-seed a .part file to verify HTTP Range resume.
	partFile := filepath.Join(modelsDir, "org__qwen-test", "Q4_K_M", "qwen-Q4_K_M-00001-of-00002.gguf.part")
	if err := os.MkdirAll(filepath.Dir(partFile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(partFile, []byte(payload1[:6]), 0o644); err != nil {
		t.Fatal(err)
	}

	files := make([]string, len(splitEntry.Files))
	for i, f := range splitEntry.Files {
		files[i] = f.Path
	}
	job, err := mgr.StartDownload(DownloadRequest{
		Repo:       "org/qwen-test",
		Files:      files,
		MMProjFile: listing.MMProjFiles[0].Path,
	})
	if err != nil {
		t.Fatalf("StartDownload: %v", err)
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
	if job.Status != "completed" || !job.Resumed {
		t.Fatalf("expected completed resumed job, got %+v", job)
	}

	got1, err := os.ReadFile(job.PrimaryPath)
	if err != nil || string(got1) != payload1 {
		t.Fatalf("resumed shard content = %q err=%v, want %q", string(got1), err, payload1)
	}

	local := mgr.ListLocal()
	if len(local) != 1 || local[0].ShardCount != 2 || local[0].SizeBytes != int64(len(payload1)+len(payload2)) {
		t.Fatalf("unexpected ListLocal: %+v", local)
	}

	// Guard against path traversal deletion.
	if err := mgr.DeleteLocal("../escape.gguf"); err == nil {
		t.Fatal("expected traversal delete error")
	}

	if err := mgr.DeleteLocal(local[0].RelPath); err != nil {
		t.Fatalf("DeleteLocal: %v", err)
	}
	if len(mgr.ListLocal()) != 0 {
		t.Fatal("expected 0 local models after deleting split set")
	}
}

func TestMultiFolderModelLibraryListFindAndSafeDelete(t *testing.T) {
	tmp := t.TempDir()
	primaryDir := filepath.Join(tmp, "weights-c")
	extraDir := filepath.Join(tmp, "weights-e")
	outsideFile := filepath.Join(tmp, "outside.gguf")
	if err := os.MkdirAll(primaryDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(extraDir, 0o755); err != nil {
		t.Fatal(err)
	}

	pModel := filepath.Join(primaryDir, "Qwen4-35B-A3B-NVFP4.basalt")
	eModel := filepath.Join(extraDir, "Gemma-4-12B-it-F8.basalt")
	eStarter := filepath.Join(extraDir, "qwen2.5-0.5b-instruct-q4_k_m.gguf")
	for _, p := range []string{pModel, eModel, eStarter, outsideFile} {
		if err := os.WriteFile(p, []byte("weights"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	mgr := NewManager(func() string { return primaryDir })
	mgr.SetExtraModelsDirsFunc(func() []string { return []string{extraDir, primaryDir} })

	allDirs := mgr.AllModelsDirs()
	if len(allDirs) != 2 {
		t.Fatalf("expected 2 deduplicated model dirs, got %+v", allDirs)
	}

	local := mgr.ListLocal()
	if len(local) != 3 {
		t.Fatalf("expected 3 local models across primary+extra dirs, got %d: %+v", len(local), local)
	}

	// FindLocalFile detects files in extra library folder too.
	foundPath, ok := mgr.FindLocalFile("jesdga/Gemma-4-Basalt", "Gemma-4-12B-it-F8.basalt")
	if !ok || foundPath != eModel {
		t.Fatalf("expected FindLocalFile -> %q, got ok=%v path=%q", eModel, ok, foundPath)
	}
	foundStarter, ok := mgr.FindLocalFile("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
	if !ok || foundStarter != eStarter {
		t.Fatalf("expected starter FindLocalFile -> %q, got ok=%v path=%q", eStarter, ok, foundStarter)
	}

	// Reject deleting a file outside configured model folders.
	if err := mgr.DeleteLocalByPath("", outsideFile); err == nil {
		t.Fatal("expected error deleting file outside configured library folders")
	}

	// Allow deleting a file inside an extra library folder by full path.
	if err := mgr.DeleteLocalByPath("Gemma-4-12B-it-F8.basalt", eModel); err != nil {
		t.Fatalf("DeleteLocalByPath extra folder: %v", err)
	}
	if _, err := os.Stat(eModel); !os.IsNotExist(err) {
		t.Fatalf("expected %q removed, err=%v", eModel, err)
	}
}

func TestDetectParamsB(t *testing.T) {
	tests := []struct {
		name string
		want float64
	}{
		{"Qwen4-35B-A3B-NVFP4.basalt", 35},
		{"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 35},
		{"Qwen4-A3B-35B.gguf", 35},
		{"Gemma-4-26B-A4B-it-NVFP4-F8.basalt", 26},
		{"gemma-4-E2B-it-Q4_K_M.gguf", 2},
		{"gemma-4-E4B-it-UD-Q4_K_XL.gguf", 4},
		{"Muse-Glimmer-1.5-30B-NVFP4.basalt", 30},
		{"Qwen3.8-27B-UD-Q5_K_M.gguf", 27},
		{"gemma-4-12b-it-UD-Q4_K_XL.gguf", 12},
		{"Qwen3.5-9B-UD-Q4_K_XL.gguf", 9},
		{"Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", 0.5},
		{"Phi-4-mini-3.8B-Q4_K_M.gguf", 3.8},
		{"Mixtral-8x7B-Instruct-v0.1.Q4_K_M.gguf", 56},
		{"SmolLM2-360M-Instruct-Q8_0.gguf", 0.36},
		{"only-active-A3B-Q4_K_M.gguf", 0},
		{"unknown-model-BF16.gguf", 0},
		{"dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf", 30},
	}
	for _, tc := range tests {
		got := DetectParamsB(tc.name)
		if got != tc.want {
			t.Errorf("DetectParamsB(%q) = %v, want %v", tc.name, got, tc.want)
		}
	}
}
