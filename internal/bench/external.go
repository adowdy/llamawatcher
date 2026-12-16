package bench

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"
)

func boolPtr(b bool) *bool { return &b }

func resolveExternalBinary(envKey string, candidates ...string) (string, bool) {
	if envKey != "" {
		if custom := strings.TrimSpace(os.Getenv(envKey)); custom != "" {
			return custom, true
		}
	}
	for _, c := range candidates {
		if p, err := exec.LookPath(c); err == nil && p != "" {
			return p, true
		}
	}
	return "", false
}

func runExternalCLI(ctx context.Context, bin string, args ...string) (string, int64, error) {
	cmd := exec.CommandContext(ctx, bin, args...)
	hideWindow(cmd)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	start := time.Now()
	err := cmd.Run()
	elapsedMs := time.Since(start).Milliseconds()
	return out.String(), elapsedMs, err
}

var (
	benchyPPRe   = regexp.MustCompile(`(?i)\bpp\d*\s*[:=]\s*(\d+(?:\.\d+)?)`)
	benchyTGRe   = regexp.MustCompile(`(?i)\btg\d*\s*[:=]\s*(\d+(?:\.\d+)?)`)
	pctScoreRe   = regexp.MustCompile(`(?i)(?:accuracy|score|pass(?:ed)?|total)\s*[:=]\s*(\d+(?:\.\d+)?)\s*%?`)
)

// LlamaBenchySuite wraps the external `llama-benchy` throughput CLI into LlamaWatcher's Suite interface.
type LlamaBenchySuite struct{}

func (s *LlamaBenchySuite) Info() SuiteInfo {
	_, ok := resolveExternalBinary("LLAMAWATCHER_LLAMA_BENCHY_CMD", "llama-benchy", "llama-benchy.exe")
	return SuiteInfo{
		ID:                "ext-llama-benchy",
		Name:              "llama-benchy (Throughput)",
		Description:       "Runs external llama-benchy CLI against the active OpenAI /v1 endpoint and captures pp/tg throughput metrics.",
		Category:          "external",
		EstimatedDuration: "~20s",
		TaskCount:         1,
		Kind:              "external",
		Available:         boolPtr(ok),
		InstallHint:       "Install llama-benchy on PATH or set LLAMAWATCHER_LLAMA_BENCHY_CMD",
	}
}

func (s *LlamaBenchySuite) Run(ctx context.Context, _ *Client, target Target, progress ProgressFunc) ([]TaskResult, error) {
	bin, ok := resolveExternalBinary("LLAMAWATCHER_LLAMA_BENCHY_CMD", "llama-benchy", "llama-benchy.exe")
	if !ok {
		return nil, fmt.Errorf("llama-benchy not found (%s)", s.Info().InstallHint)
	}
	if progress != nil {
		progress(0, 1, "llama-benchy", nil)
	}
	baseURL := strings.TrimRight(target.EndpointURL, "/") + "/v1"
	out, wallMs, err := runExternalCLI(ctx, bin, "--base-url", baseURL, "--model", target.ModelName)
	if err != nil {
		return nil, fmt.Errorf("llama-benchy failed: %w (%s)", err, strings.TrimSpace(out))
	}
	res := parseLlamaBenchyOutput(out, wallMs)
	if progress != nil {
		progress(1, 1, "llama-benchy", &res)
	}
	return []TaskResult{res}, nil
}

func parseLlamaBenchyOutput(out string, wallMs int64) TaskResult {
	var parsed struct {
		PromptTPS float64 `json:"prompt_tps"`
		GenTPS    float64 `json:"gen_tps"`
		PP        float64 `json:"pp"`
		TG        float64 `json:"tg"`
		TTFTMs    int64   `json:"ttft_ms"`
	}
	var pp, tg float64
	var ttft int64
	if json.Unmarshal([]byte(strings.TrimSpace(out)), &parsed) == nil && (parsed.GenTPS > 0 || parsed.TG > 0 || parsed.PromptTPS > 0 || parsed.PP > 0) {
		pp = max(parsed.PromptTPS, parsed.PP)
		tg = max(parsed.GenTPS, parsed.TG)
		ttft = parsed.TTFTMs
	} else {
		if m := benchyPPRe.FindStringSubmatch(out); len(m) == 2 {
			pp, _ = strconv.ParseFloat(m[1], 64)
		}
		if m := benchyTGRe.FindStringSubmatch(out); len(m) == 2 {
			tg, _ = strconv.ParseFloat(m[1], 64)
		}
	}
	passed := tg > 0 || pp > 0
	score := 0.0
	if passed {
		score = 100
	}
	detail := fmt.Sprintf("pp=%.1f tok/s, tg=%.1f tok/s", pp, tg)
	return FinalizeTaskScore("ext-llama-benchy", "llama-benchy Throughput", "speed", score, passed, 1.0, detail, ChatResult{
		WallTimeMs: wallMs,
		TTFTMs:     ttft,
		PromptTPS:  pp,
		GenTPS:     tg,
	}, TaskBudget{IdealWallMs: 20000})
}

// SACBSuite wraps llama.cpp's llama-eval.py / SACB CLI evaluator.
type SACBSuite struct{}

func (s *SACBSuite) Info() SuiteInfo {
	_, ok := resolveExternalBinary("LLAMAWATCHER_SACB_CMD", "llama-eval.py", "sacb")
	return SuiteInfo{
		ID:                "ext-sacb",
		Name:              "SACB / llama-eval.py",
		Description:       "Runs external llama-eval.py (SACB) CLI against the active server endpoint.",
		Category:          "external",
		EstimatedDuration: "~60s",
		TaskCount:         1,
		Kind:              "external",
		Available:         boolPtr(ok),
		InstallHint:       "Place llama-eval.py / sacb on PATH or set LLAMAWATCHER_SACB_CMD",
	}
}

func (s *SACBSuite) Run(ctx context.Context, _ *Client, target Target, progress ProgressFunc) ([]TaskResult, error) {
	bin, ok := resolveExternalBinary("LLAMAWATCHER_SACB_CMD", "llama-eval.py", "sacb")
	if !ok {
		return nil, fmt.Errorf("SACB / llama-eval.py not found (%s)", s.Info().InstallHint)
	}
	if progress != nil {
		progress(0, 1, "SACB", nil)
	}
	out, wallMs, err := runExternalCLI(ctx, bin, "--url", target.EndpointURL, "--model", target.ModelName)
	if err != nil {
		return nil, fmt.Errorf("SACB failed: %w (%s)", err, strings.TrimSpace(out))
	}
	res := parseExternalScoreOutput("ext-sacb", "SACB Evaluation", "reasoning", out, wallMs)
	if progress != nil {
		progress(1, 1, "SACB", &res)
	}
	return []TaskResult{res}, nil
}

// ToolerySuite wraps the external `toolery` tool-calling benchmark CLI.
type ToolerySuite struct{}

func (s *ToolerySuite) Info() SuiteInfo {
	_, ok := resolveExternalBinary("LLAMAWATCHER_TOOLERY_CMD", "toolery", "toolery.exe")
	return SuiteInfo{
		ID:                "ext-toolery",
		Name:              "Toolery (Tool Calling)",
		Description:       "Runs external toolery CLI suite to evaluate structured function/tool-call accuracy.",
		Category:          "external",
		EstimatedDuration: "~45s",
		TaskCount:         1,
		Kind:              "external",
		Available:         boolPtr(ok),
		InstallHint:       "Install toolery on PATH or set LLAMAWATCHER_TOOLERY_CMD",
	}
}

func (s *ToolerySuite) Run(ctx context.Context, _ *Client, target Target, progress ProgressFunc) ([]TaskResult, error) {
	bin, ok := resolveExternalBinary("LLAMAWATCHER_TOOLERY_CMD", "toolery", "toolery.exe")
	if !ok {
		return nil, fmt.Errorf("toolery not found (%s)", s.Info().InstallHint)
	}
	if progress != nil {
		progress(0, 1, "Toolery", nil)
	}
	baseURL := strings.TrimRight(target.EndpointURL, "/") + "/v1"
	out, wallMs, err := runExternalCLI(ctx, bin, "--base-url", baseURL, "--model", target.ModelName)
	if err != nil {
		return nil, fmt.Errorf("toolery failed: %w (%s)", err, strings.TrimSpace(out))
	}
	res := parseExternalScoreOutput("ext-toolery", "Toolery Function Calling", "tools", out, wallMs)
	if progress != nil {
		progress(1, 1, "Toolery", &res)
	}
	return []TaskResult{res}, nil
}

func parseExternalScoreOutput(id, name, category, out string, wallMs int64) TaskResult {
	var parsed struct {
		Score    float64 `json:"score"`
		Accuracy float64 `json:"accuracy"`
		GenTPS   float64 `json:"gen_tps"`
	}
	score := -1.0
	var genTPS float64
	if json.Unmarshal([]byte(strings.TrimSpace(out)), &parsed) == nil {
		if parsed.Score > 0 {
			score = parsed.Score
		} else if parsed.Accuracy > 0 {
			score = parsed.Accuracy
		}
		genTPS = parsed.GenTPS
	}
	if score < 0 {
		if m := pctScoreRe.FindStringSubmatch(out); len(m) == 2 {
			score, _ = strconv.ParseFloat(m[1], 64)
		}
	}
	if score < 0 {
		score = 100 // exit code 0 fallback
	}
	if score <= 1.0 && score > 0 {
		score *= 100.0
	}
	if score > 100 {
		score = 100
	}
	return FinalizeTaskScore(id, name, category, score, score >= 50, 1.0, fmt.Sprintf("score=%.1f%%", score), ChatResult{
		WallTimeMs: wallMs,
		GenTPS:     genTPS,
	}, TaskBudget{IdealWallMs: 30000})
}
