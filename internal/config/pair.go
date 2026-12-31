package config

import (
	"fmt"
	"strings"
)

// CompanionConfig defines an optional co-resident second model server (typically a 32K subagent)
// managed atomically alongside the primary Planner inside one RunConfig YAML and served together
// through LlamaWatcher's built-in Pair Mux proxy on the primary host:port.
type CompanionConfig struct {
	Name       string            `yaml:"name,omitempty" json:"name,omitempty"`
	Alias      string            `yaml:"alias,omitempty" json:"alias,omitempty"` // default "subagent"
	Engine     string            `yaml:"engine,omitempty" json:"engine,omitempty"`
	RuntimeDir string            `yaml:"runtime_dir,omitempty" json:"runtime_dir,omitempty"`
	Binary     string            `yaml:"binary,omitempty" json:"binary,omitempty"`
	HealthPath string            `yaml:"health_path,omitempty" json:"health_path,omitempty"`
	Env        map[string]string `yaml:"env,omitempty" json:"env,omitempty"`
	Model      string            `yaml:"model,omitempty" json:"model,omitempty"`
	MMProj     string            `yaml:"mmproj,omitempty" json:"mmproj,omitempty"`
	Args       map[string]any    `yaml:"args,omitempty" json:"args,omitempty"`
	ExtraArgs  []string          `yaml:"extra_args,omitempty" json:"extra_args,omitempty"`
	Port       int               `yaml:"port,omitempty" json:"port,omitempty"` // optional internal loopback port
}

// SubagentProfileConfig enables Shared-Weights Dual-Profile orchestration on a single parallel>=2 engine:
// one model stays loaded in VRAM (saving 10+ GiB vs two models) while the built-in Pair Mux exposes
// both 'planner' and 'subagent' aliases on host:port and injects distinct reasoning_effort defaults per alias.
type SubagentProfileConfig struct {
	Alias                 string `yaml:"alias,omitempty" json:"alias,omitempty"`                                       // default "subagent"
	PlannerEffort         string `yaml:"planner_reasoning_effort,omitempty" json:"planner_reasoning_effort,omitempty"` // optional default effort for planner alias (e.g. "medium")
	ReasoningEffort       string `yaml:"reasoning_effort,omitempty" json:"reasoning_effort,omitempty"`                 // injected on subagent alias when omitted (e.g. "low" or "none")
	ReasoningBudgetTokens int    `yaml:"reasoning_budget_tokens,omitempty" json:"reasoning_budget_tokens,omitempty"`   // optional thinking token cap on subagent alias
}

// IsPair reports whether rc manages both a primary Planner and a co-resident Companion subagent (2 processes).
func (rc RunConfig) IsPair() bool {
	return rc.Companion != nil && strings.TrimSpace(rc.Companion.Model) != ""
}

// IsSharedPair reports whether rc exposes planner + subagent aliases backed by ONE shared-weights parallel engine.
func (rc RunConfig) IsSharedPair() bool {
	return !rc.IsPair() && rc.SubagentProfile != nil
}

// UsesPairMux reports whether rc launches behind LlamaWatcher's built-in Pair Mux proxy.
func (rc RunConfig) UsesPairMux() bool {
	return rc.IsPair() || rc.IsSharedPair()
}

// PlannerAlias returns the Pair Mux model alias for the primary model (default "planner").
func (rc RunConfig) PlannerAlias() string {
	if a := strings.TrimSpace(rc.PairAlias); a != "" {
		return a
	}
	return "planner"
}

// CompanionAlias returns the Pair Mux model alias for the companion or shared-profile subagent (default "subagent").
func (rc RunConfig) CompanionAlias() string {
	if rc.Companion != nil {
		if a := strings.TrimSpace(rc.Companion.Alias); a != "" {
			return a
		}
	}
	if rc.SubagentProfile != nil {
		if a := strings.TrimSpace(rc.SubagentProfile.Alias); a != "" {
			return a
		}
	}
	return "subagent"
}

// PlannerInternalRunConfig builds the internal loopback RunConfig for the primary Planner process
// behind the Pair Mux proxy (stripping public API-key flags since the Pair Mux enforces auth).
func (rc RunConfig) PlannerInternalRunConfig(internalPort int) RunConfig {
	p := rc
	p.Companion = nil
	p.SubagentProfile = nil
	p.Host = "127.0.0.1"
	p.Port = internalPort
	p.Args = stripAuthArgs(rc.Args)
	p.Env = copyEnvMap(rc.Env)
	if len(rc.ExtraArgs) > 0 {
		p.ExtraArgs = append([]string(nil), rc.ExtraArgs...)
	}
	return p
}

// CompanionRunConfig builds the internal loopback RunConfig for the co-resident Companion subagent.
func (rc RunConfig) CompanionRunConfig(internalPort int) RunConfig {
	if rc.Companion == nil {
		return RunConfig{}
	}
	c := rc.Companion
	eng := NormalizeEngine(c.Engine)
	if strings.TrimSpace(c.Engine) == "" {
		eng = NormalizeEngine(rc.Engine)
	}
	name := strings.TrimSpace(c.Name)
	if name == "" {
		name = rc.Name + " · " + rc.CompanionAlias()
	}
	env := copyEnvMap(rc.Env)
	if env == nil {
		env = map[string]string{}
	}
	for k, v := range c.Env {
		env[k] = v
	}
	return RunConfig{
		ID:         rc.ID + "-companion",
		Engine:     eng,
		Name:       name,
		RuntimeDir: strings.TrimSpace(c.RuntimeDir),
		Binary:     strings.TrimSpace(c.Binary),
		Priority:   rc.Priority,
		HealthPath: strings.TrimSpace(c.HealthPath),
		Env:        env,
		Host:       "127.0.0.1",
		Port:       internalPort,
		Model:      strings.TrimSpace(c.Model),
		MMProj:     strings.TrimSpace(c.MMProj),
		Args:       stripAuthArgs(c.Args),
		ExtraArgs:  append([]string(nil), c.ExtraArgs...),
	}
}

// ExtractPairAPIKeyRaw returns any configured api-key / api-key-file value from top-level args
// (which may contain ${secret:engine_api_key} or ${secret_file:engine_api_key}) so the Pair Mux
// can enforce the exact same Bearer authentication contract on the unified host:port.
func ExtractPairAPIKeyRaw(rc RunConfig) (raw string, isFilePlaceholder bool) {
	for _, key := range []string{"api-key", "api_key"} {
		if v, ok := rc.Args[key]; ok {
			if s := strings.TrimSpace(fmt.Sprint(v)); s != "" && s != "<nil>" {
				return s, false
			}
		}
	}
	for _, key := range []string{"api-key-file", "api_key_file"} {
		if v, ok := rc.Args[key]; ok {
			if s := strings.TrimSpace(fmt.Sprint(v)); s != "" && s != "<nil>" {
				return s, true
			}
		}
	}
	return "", false
}

func stripAuthArgs(args map[string]any) map[string]any {
	if len(args) == 0 {
		return nil
	}
	out := make(map[string]any, len(args))
	for k, v := range args {
		low := strings.ToLower(strings.TrimLeft(strings.TrimSpace(k), "-"))
		switch low {
		case "api-key", "api_key", "api-key-file", "api_key_file", "api-key-env", "api_key_env":
			continue
		}
		out[k] = v
	}
	return out
}

// BuildPairPreviews returns the command previews for both internal processes in a Pair RunConfig.
func BuildPairPreviews(app AppConfig, rc RunConfig, plannerPort, companionPort int) (plannerPreview, companionPreview CommandPreview) {
	plannerPreview = buildSingleCommand(app, rc.PlannerInternalRunConfig(plannerPort))
	companionPreview = buildSingleCommand(app, rc.CompanionRunConfig(companionPort))
	return plannerPreview, companionPreview
}

func buildPairPreview(app AppConfig, rc RunConfig) CommandPreview {
	pPort := 18082
	pubHost := strings.TrimSpace(rc.Host)
	if pubHost == "" || pubHost == "0.0.0.0" || pubHost == "::" {
		pubHost = "127.0.0.1"
	}
	pubPort := rc.Port
	if pubPort <= 0 {
		pubPort = 8082
	}
	pubEndpoint := fmt.Sprintf("http://%s:%d", pubHost, pubPort)

	if rc.IsSharedPair() {
		plannerPrev := buildSingleCommand(app, rc.PlannerInternalRunConfig(pPort))
		merged := plannerPrev
		merged.IsPair = true
		merged.SharedWeights = true
		merged.PairAliases = []string{rc.PlannerAlias(), rc.CompanionAlias()}
		merged.EndpointURL = pubEndpoint
		merged.HealthURL = pubEndpoint + "/health"
		return merged
	}

	cPort := 18083
	if rc.Companion != nil && rc.Companion.Port > 0 {
		cPort = rc.Companion.Port
	}
	plannerPrev, compPrev := BuildPairPreviews(app, rc, pPort, cPort)

	merged := plannerPrev
	merged.IsPair = true
	merged.PairAliases = []string{rc.PlannerAlias(), rc.CompanionAlias()}
	merged.EndpointURL = pubEndpoint
	merged.HealthURL = pubEndpoint + "/health"
	compCopy := compPrev
	merged.Companion = &compCopy

	for _, w := range compPrev.Warnings {
		merged.Warnings = append(merged.Warnings, fmt.Sprintf("[%s] %s", rc.CompanionAlias(), w))
	}
	for _, e := range compPrev.LaunchErrors {
		merged.LaunchErrors = append(merged.LaunchErrors, fmt.Sprintf("[%s] %s", rc.CompanionAlias(), e))
	}
	return merged
}
