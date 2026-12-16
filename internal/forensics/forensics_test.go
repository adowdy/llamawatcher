package forensics

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
)

func TestAnalyzeCrashLogs(t *testing.T) {
	cat, _, matched, excerpt := AnalyzeCrashLogs([]string{
		"loading tensors...",
		"ggml_cuda_op_mul_mat: CUDA_ERROR_OUT_OF_MEMORY: out of memory",
	})
	if cat != "cuda_oom" || len(matched) == 0 || len(excerpt) != 2 {
		t.Fatalf("unexpected OOM analysis: cat=%q matched=%v excerpt=%v", cat, matched, excerpt)
	}

	cat2, _, _, _ := AnalyzeCrashLogs([]string{"error: address already in use on 0.0.0.0:8080"})
	if cat2 != "port_in_use" {
		t.Fatalf("expected port_in_use, got %q", cat2)
	}

	cat3, _, _, _ := AnalyzeCrashLogs([]string{"clean normal line"})
	if cat3 != "unknown" {
		t.Fatalf("expected unknown fallback, got %q", cat3)
	}
}

func TestStoreAndWebhook(t *testing.T) {
	path := filepath.Join(t.TempDir(), "data", "crashes.jsonl")
	st := NewStore(path)
	rec, err := st.Record(CrashRecord{
		EventType: "crash",
		ConfigID:  "qwen4",
		Engine:    "llama.cpp",
		ExitCode:  139,
		Category:  "cuda_oom",
		Summary:   "Out of VRAM",
	})
	if err != nil {
		t.Fatalf("Record: %v", err)
	}

	st2 := NewStore(path)
	list := st2.List()
	if len(list) != 1 || list[0].ID != rec.ID {
		t.Fatalf("expected persisted crash record, got %+v", list)
	}

	var gotPayload map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotPayload)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	if err := SendWebhook(context.Background(), srv.Client(), srv.URL, rec); err != nil {
		t.Fatalf("SendWebhook: %v", err)
	}
	if gotPayload["event"] != "crash" || gotPayload["config_id"] != "qwen4" || gotPayload["content"] == "" {
		t.Fatalf("unexpected webhook payload: %+v", gotPayload)
	}

	if err := st2.Clear(); err != nil {
		t.Fatalf("Clear: %v", err)
	}
	if len(st2.List()) != 0 {
		t.Fatal("expected 0 records after Clear")
	}
}
