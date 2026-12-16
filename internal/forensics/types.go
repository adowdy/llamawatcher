package forensics

import "time"

// CrashRecord persists one crash, circuit-breaker trip, or auto-recovery event in data/crashes.jsonl.
type CrashRecord struct {
	ID              string    `json:"id"`
	Timestamp       time.Time `json:"timestamp"`
	EventType       string    `json:"event_type"` // crash | circuit_breaker | recovered
	ConfigID        string    `json:"config_id"`
	ConfigName      string    `json:"config_name,omitempty"`
	Engine          string    `json:"engine,omitempty"`
	ExitCode        int       `json:"exit_code"`
	RestartAttempt  int       `json:"restart_attempt,omitempty"`
	Category        string    `json:"category"` // cuda_oom | gpu_error | port_in_use | model_load | segfault | recovered | unknown
	Summary         string    `json:"summary"`
	MatchedPatterns []string  `json:"matched_patterns,omitempty"`
	Excerpt         []string  `json:"excerpt,omitempty"`
}
