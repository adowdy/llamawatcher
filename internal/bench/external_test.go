package bench

import (
	"testing"
)

func TestParseExternalSuiteOutputs(t *testing.T) {
	resJSON := parseLlamaBenchyOutput(`{"pp": 620.5, "tg": 84.2, "ttft_ms": 110}`, 4200)
	if !resJSON.Passed || resJSON.PromptTPS != 620.5 || resJSON.GenTPS != 84.2 || resJSON.TTFTMs != 110 {
		t.Fatalf("unexpected llama-benchy JSON parse: %+v", resJSON)
	}

	resText := parseLlamaBenchyOutput("pp512: 500.0 t/s\ntg128: 72.5 t/s\n", 5000)
	if !resText.Passed || resText.PromptTPS != 500.0 || resText.GenTPS != 72.5 {
		t.Fatalf("unexpected llama-benchy text parse: %+v", resText)
	}

	sacb := parseExternalScoreOutput("ext-sacb", "SACB", "reasoning", "Overall Score: 88.5%", 12000)
	if !sacb.Passed || sacb.Score != 88.5 {
		t.Fatalf("unexpected SACB parse: %+v", sacb)
	}

	toolery := parseExternalScoreOutput("ext-toolery", "Toolery", "tools", `{"accuracy": 0.92, "gen_tps": 64.0}`, 8000)
	if !toolery.Passed || toolery.Score != 92.0 || toolery.GenTPS != 64.0 {
		t.Fatalf("unexpected Toolery parse: %+v", toolery)
	}
}
