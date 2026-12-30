package bench

import (
	"context"
	"time"

	"github.com/adowdy/llamawatcher/internal/gpu"
)

// SuiteInfo describes a registered benchmark suite (built-in or external).
type SuiteInfo struct {
	ID                string `json:"id"`
	Name              string `json:"name"`
	Description       string `json:"description"`
	Category          string `json:"category"` // smoke | rigor | frontier | stress | external
	Tier              int    `json:"tier,omitempty"`
	EstimatedDuration string `json:"estimated_duration"`
	TaskCount         int    `json:"task_count"`
	Kind              string `json:"kind"` // builtin | yaml | external
	Available         *bool  `json:"available,omitempty"`
	InstallHint       string `json:"install_hint,omitempty"`
}

// Target identifies the running inference server endpoint and active config snapshot.
type Target struct {
	EndpointURL string         `json:"endpoint_url"`
	APIKey      string         `json:"-"`
	Engine      string         `json:"engine,omitempty"`
	ModelName   string         `json:"model_name"`
	ConfigID    string         `json:"config_id"`
	ConfigName  string         `json:"config_name"`
	ConfigHash  string         `json:"config_hash"`
	RuntimeDir  string         `json:"runtime_dir"`
	ContextSize int            `json:"context_size"`
	Args        map[string]any `json:"args,omitempty"`
}

// TaskBudget sets expectations used to evaluate thinking efficiency and speed.
type TaskBudget struct {
	IdealWallMs         int64
	IdealReasoningRatio float64
	MaxReasoningTokens  int
}

// TaskResult stores deterministic grading, speed, and token-efficiency telemetry for one task.
type TaskResult struct {
	ID              string   `json:"id"`
	Name            string   `json:"name"`
	Category        string   `json:"category"`
	Tier            int      `json:"tier,omitempty"`
	Passed          bool     `json:"passed"`
	Score           float64  `json:"score"`
	Weight          float64  `json:"weight"`
	Detail          string   `json:"detail"`
	WallTimeMs      int64    `json:"wall_time_ms"`
	TTFTMs          int64    `json:"ttft_ms"`
	PromptTokens    int      `json:"prompt_tokens"`
	ContentTokens   int      `json:"content_tokens"`
	ReasoningTokens int      `json:"reasoning_tokens"`
	TotalTokens     int      `json:"total_tokens"`
	PromptTPS       float64  `json:"prompt_tps"`
	GenTPS          float64  `json:"gen_tps"`
	ReasoningRatio  float64  `json:"reasoning_ratio"`
	Flags           []string `json:"flags,omitempty"`
	Transcript      string   `json:"transcript,omitempty"`
}

// SpeedTierInfo classifies measured token-generation speed into human/agentic responsiveness bands.
// It is ONLY populated from real measured benchmark runs (never estimated).
type SpeedTierInfo struct {
	ID          string `json:"id"`                    // too-slow | human-reading | agentic-poor | agentic-medium | agentic-fast | agentic-plaid
	Label       string `json:"label"`                 // Display label (e.g. "agentic-plaid")
	Range       string `json:"range"`                 // e.g. "90+ tok/s"
	Description string `json:"description,omitempty"` // Tooltip explanation of real-world usability
}

// ScoreSummary aggregates Speed vs. Intelligence and anti-overthinking metrics for a run.
type ScoreSummary struct {
	Intelligence         float64        `json:"intelligence"`           // 0-100 baseline + up to 50 per higher tier
	MaxIntelligence      float64        `json:"max_intelligence,omitempty"`
	SpeedScore           float64        `json:"speed_score"`            // 0-100 responsiveness from wall time + TTFT
	Efficiency           float64        `json:"efficiency"`             // 0.40-1.00 overthinking/loop/truncation multiplier
	ValueScore           float64        `json:"value_score"`            // 0-100 Intelligence * (0.75 + 0.25*Speed/100) * Efficiency
	PassedTasks          int            `json:"passed_tasks"`
	TotalTasks           int            `json:"total_tasks"`
	TotalWallSec         float64        `json:"total_wall_sec"`
	AvgTTFTMs            int64          `json:"avg_ttft_ms"`
	AvgPromptTPS         float64        `json:"avg_prompt_tps"`
	AvgGenTPS            float64        `json:"avg_gen_tps"`
	SpeedTier            *SpeedTierInfo `json:"speed_tier,omitempty"`
	TotalReasoningTokens int            `json:"total_reasoning_tokens"`
	TotalContentTokens   int            `json:"total_content_tokens"`
	ReasoningOverheadPct float64        `json:"reasoning_overhead_pct"`
	Flags                []string       `json:"flags,omitempty"`
}

// RunRecord is persisted per benchmark execution for apples-to-apples comparisons.
type RunRecord struct {
	RunID         string        `json:"run_id"`
	StartedAt     time.Time     `json:"started_at"`
	CompletedAt   time.Time     `json:"completed_at,omitempty"`
	Status        string        `json:"status"` // running | completed | failed | cancelled
	SuiteID       string        `json:"suite_id"`
	SuiteName     string        `json:"suite_name"`
	SuiteCategory string        `json:"suite_category,omitempty"`
	Engine        string        `json:"engine,omitempty"`
	ConfigID      string        `json:"config_id"`
	ConfigName    string        `json:"config_name"`
	ConfigHash    string        `json:"config_hash"`
	RuntimeDir    string        `json:"runtime_dir"`
	EndpointURL   string        `json:"endpoint_url"`
	ModelReported string        `json:"model_reported,omitempty"`
	ContextSize   int           `json:"context_size"`
	GPUSnapshot   []gpu.GPUInfo `json:"gpu_snapshot,omitempty"`
	ProgressDone  int           `json:"progress_done"`
	ProgressTotal int           `json:"progress_total"`
	CurrentTask   string        `json:"current_task,omitempty"`
	Summary       ScoreSummary  `json:"summary"`
	Tasks         []TaskResult  `json:"tasks"`
	Error         string        `json:"error,omitempty"`
}

// ProgressFunc reports task progress during a suite run.
type ProgressFunc func(done, total int, currentTask string, completed *TaskResult)

// Suite defines a pluggable benchmark suite (internal Go or future external runner).
type Suite interface {
	Info() SuiteInfo
	Run(ctx context.Context, client *Client, target Target, progress ProgressFunc) ([]TaskResult, error)
}
