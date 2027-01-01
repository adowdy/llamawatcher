package bench

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
	"gopkg.in/yaml.v3"
)

// SuiteWarning describes a non-fatal YAML load/validation error for a file in suites/.
type SuiteWarning struct {
	ID    string `json:"id,omitempty"`
	File  string `json:"file"`
	Path  string `json:"path"`
	Error string `json:"error"`
}

// CustomSuiteFile represents a custom YAML file in suites/ with its raw source and parse status.
type CustomSuiteFile struct {
	ID      string `json:"id"`
	File    string `json:"file"`
	Path    string `json:"path"`
	Valid   bool   `json:"valid"`
	Error   string `json:"error,omitempty"`
	RawYAML string `json:"raw_yaml"`
}

// CustomSuiteSpec defines a user-authored YAML benchmark suite under suites/.
type CustomSuiteSpec struct {
	ID                string           `yaml:"id"`
	Name              string           `yaml:"name"`
	Description       string           `yaml:"description"`
	Category          string           `yaml:"category"` // rigor (default) | custom | smoke
	EstimatedDuration string           `yaml:"estimated_duration"`
	Tasks             []CustomTaskSpec `yaml:"tasks"`
}

// CustomTaskSpec defines one prompt + deterministic assertion set inside a custom suite.
type CustomTaskSpec struct {
	ID                 string         `yaml:"id"`
	Name               string         `yaml:"name"`
	Category           string         `yaml:"category"`
	Weight             float64        `yaml:"weight"`
	Temperature        *float64       `yaml:"temperature"`
	MaxTokens          int            `yaml:"max_tokens"`
	TimeoutSec         int            `yaml:"timeout_sec"`
	IdealWallMs        int64          `yaml:"ideal_wall_ms"`
	MaxReasoningTokens int            `yaml:"max_reasoning_tokens"`
	System             string         `yaml:"system"`
	Prompt             string         `yaml:"prompt"`
	Checks             CustomCheckSet `yaml:"checks"`
}

// CustomCheckSet defines deterministic grading assertions for a custom YAML task.
type CustomCheckSet struct {
	JSON        bool           `yaml:"json"`
	JSONFields  map[string]any `yaml:"json_fields"`
	Contains    []string       `yaml:"contains"`
	NotContains []string       `yaml:"not_contains"`
	Regex       []string       `yaml:"regex"`
}

// CustomYAMLSuite adapts a CustomSuiteSpec into the pluggable Suite interface.
type CustomYAMLSuite struct {
	spec CustomSuiteSpec
}

// LoadCustomSuitesFromDir loads valid YAML suites while surfacing per-file parse errors as warnings instead of aborting valid siblings.
func LoadCustomSuitesFromDir(suitesDir string) ([]Suite, []SuiteWarning, error) {
	if suitesDir == "" {
		return nil, nil, nil
	}
	entries, err := os.ReadDir(suitesDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil, nil
		}
		return nil, nil, fmt.Errorf("read suites dir %s: %w", suitesDir, err)
	}

	var out []Suite
	var warnings []SuiteWarning
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if strings.HasPrefix(name, "_") {
			continue
		}
		ext := strings.ToLower(filepath.Ext(name))
		if ext != ".yaml" && ext != ".yml" {
			continue
		}
		fullPath := filepath.Join(suitesDir, name)
		s, lerr := LoadCustomSuiteFile(fullPath)
		if lerr != nil {
			baseID := strings.TrimSuffix(name, filepath.Ext(name))
			warnings = append(warnings, SuiteWarning{
				ID:    baseID,
				File:  name,
				Path:  fullPath,
				Error: lerr.Error(),
			})
			continue
		}
		out = append(out, s)
	}
	return out, warnings, nil
}

// LoadCustomSuitesFromDirs loads valid YAML suites from all dirs, deduplicating by suite ID (earlier dirs win).
func LoadCustomSuitesFromDirs(dirs []string) ([]Suite, []SuiteWarning, error) {
	var out []Suite
	var warnings []SuiteWarning
	seenIDs := map[string]bool{}
	var firstErr error
	for idx, rawDir := range dirs {
		dir := strings.TrimSpace(rawDir)
		if dir == "" {
			continue
		}
		loaded, warns, err := LoadCustomSuitesFromDir(dir)
		if err != nil && idx == 0 && firstErr == nil {
			firstErr = err
		}
		warnings = append(warnings, warns...)
		for _, s := range loaded {
			id := strings.ToLower(s.Info().ID)
			if seenIDs[id] {
				continue
			}
			seenIDs[id] = true
			out = append(out, s)
		}
	}
	return out, warnings, firstErr
}

// ParseCustomSuiteYAML parses and validates raw YAML text into a runnable CustomYAMLSuite.
func ParseCustomSuiteYAML(rawYAML, fallbackID string) (*CustomYAMLSuite, error) {
	var spec CustomSuiteSpec
	if err := yaml.Unmarshal([]byte(rawYAML), &spec); err != nil {
		return nil, fmt.Errorf("YAML parse error: %w", err)
	}
	if strings.TrimSpace(spec.ID) == "" {
		spec.ID = fallbackID
	}
	if strings.TrimSpace(spec.Name) == "" {
		spec.Name = spec.ID
	}
	if strings.TrimSpace(spec.Category) == "" {
		spec.Category = "custom"
	}
	if strings.TrimSpace(spec.EstimatedDuration) == "" {
		spec.EstimatedDuration = fmt.Sprintf("~%ds", max(10, len(spec.Tasks)*15))
	}
	if len(spec.Tasks) == 0 {
		return nil, fmt.Errorf("suite %q has no tasks", fallbackID)
	}
	for i := range spec.Tasks {
		t := &spec.Tasks[i]
		if strings.TrimSpace(t.ID) == "" {
			t.ID = fmt.Sprintf("task-%d", i+1)
		}
		if strings.TrimSpace(t.Name) == "" {
			t.Name = t.ID
		}
		if strings.TrimSpace(t.Category) == "" {
			t.Category = "custom"
		}
		if t.Weight <= 0 {
			t.Weight = 1.0
		}
		if t.MaxTokens <= 0 {
			t.MaxTokens = 2048
		}
		if t.TimeoutSec <= 0 {
			t.TimeoutSec = 90
		}
		if t.IdealWallMs <= 0 {
			t.IdealWallMs = 15000
		}
		if t.MaxReasoningTokens <= 0 {
			t.MaxReasoningTokens = 2500
		}
		if t.Temperature == nil {
			t.Temperature = ptrFloat(0.0)
		}
		if strings.TrimSpace(t.Prompt) == "" {
			return nil, fmt.Errorf("task %q has empty prompt", t.ID)
		}
	}
	return &CustomYAMLSuite{spec: spec}, nil
}

func LoadCustomSuiteFile(path string) (*CustomYAMLSuite, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read suite %s: %w", path, err)
	}
	baseID := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	s, err := ParseCustomSuiteYAML(string(data), baseID)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	return s, nil
}

// ListCustomSuiteFiles returns all *.yaml/*.yml files in suitesDir along with parse status and raw YAML content.
func ListCustomSuiteFiles(suitesDir string) ([]CustomSuiteFile, error) {
	if suitesDir == "" {
		return nil, nil
	}
	entries, err := os.ReadDir(suitesDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []CustomSuiteFile
	for _, e := range entries {
		if e.IsDir() || strings.HasPrefix(e.Name(), "_") {
			continue
		}
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext != ".yaml" && ext != ".yml" {
			continue
		}
		fullPath := filepath.Join(suitesDir, e.Name())
		data, rerr := os.ReadFile(fullPath)
		id := strings.TrimSuffix(e.Name(), ext)
		item := CustomSuiteFile{
			ID:      id,
			File:    e.Name(),
			Path:    fullPath,
			Valid:   true,
			RawYAML: string(data),
		}
		if rerr != nil {
			item.Valid = false
			item.Error = rerr.Error()
		} else if _, perr := ParseCustomSuiteYAML(item.RawYAML, id); perr != nil {
			item.Valid = false
			item.Error = perr.Error()
		}
		out = append(out, item)
	}
	return out, nil
}

// ListCustomSuiteFilesFromDirs lists custom YAML suite files across multiple dirs, deduplicating by ID (earlier dirs win).
func ListCustomSuiteFilesFromDirs(dirs []string) ([]CustomSuiteFile, error) {
	var out []CustomSuiteFile
	seen := map[string]bool{}
	for _, rawDir := range dirs {
		dir := strings.TrimSpace(rawDir)
		if dir == "" {
			continue
		}
		files, _ := ListCustomSuiteFiles(dir)
		for _, f := range files {
			key := strings.ToLower(f.ID)
			if seen[key] {
				continue
			}
			seen[key] = true
			out = append(out, f)
		}
	}
	return out, nil
}

// SaveCustomSuiteYAML validates rawYAML as a custom suite and writes it to suites/<id>.yaml (preserving existing .yml extension if present).
func SaveCustomSuiteYAML(suitesDir, id, rawYAML string) (CustomSuiteFile, error) {
	if err := config.ValidateID(id); err != nil {
		return CustomSuiteFile{}, err
	}
	if _, err := ParseCustomSuiteYAML(rawYAML, id); err != nil {
		return CustomSuiteFile{}, err
	}
	if err := os.MkdirAll(suitesDir, 0o755); err != nil {
		return CustomSuiteFile{}, err
	}
	target := filepath.Join(suitesDir, id+".yaml")
	ymlPath := filepath.Join(suitesDir, id+".yml")
	if _, err := os.Stat(target); errors.Is(err, os.ErrNotExist) {
		if _, err2 := os.Stat(ymlPath); err2 == nil {
			target = ymlPath
		}
	}
	if err := os.WriteFile(target, []byte(rawYAML), 0o644); err != nil {
		return CustomSuiteFile{}, err
	}
	return CustomSuiteFile{
		ID:      id,
		File:    filepath.Base(target),
		Path:    target,
		Valid:   true,
		RawYAML: rawYAML,
	}, nil
}

// DeleteCustomSuiteFile removes suites/<id>.yaml or suites/<id>.yml safely.
func DeleteCustomSuiteFile(suitesDir, id string) error {
	if err := config.ValidateID(id); err != nil {
		return err
	}
	for _, ext := range []string{".yaml", ".yml"} {
		p := filepath.Join(suitesDir, id+ext)
		if _, err := os.Stat(p); err == nil {
			return os.Remove(p)
		}
	}
	return fmt.Errorf("custom suite %q not found", id)
}

func (c *CustomYAMLSuite) Info() SuiteInfo {
	return SuiteInfo{
		ID:                c.spec.ID,
		Name:              c.spec.Name,
		Description:       c.spec.Description,
		Category:          c.spec.Category,
		EstimatedDuration: c.spec.EstimatedDuration,
		TaskCount:         len(c.spec.Tasks),
		Kind:              "yaml",
	}
}

func (c *CustomYAMLSuite) Run(ctx context.Context, client *Client, target Target, progress ProgressFunc) ([]TaskResult, error) {
	results := make([]TaskResult, 0, len(c.spec.Tasks))
	total := len(c.spec.Tasks)

	for i, task := range c.spec.Tasks {
		if ctx.Err() != nil {
			return results, ctx.Err()
		}
		if progress != nil {
			progress(i, total, task.Name, nil)
		}

		res := runCustomTask(ctx, client, target, task)
		results = append(results, res)

		if progress != nil {
			progress(i+1, total, task.Name, &res)
		}
	}
	return results, nil
}

func runCustomTask(ctx context.Context, client *Client, target Target, task CustomTaskSpec) TaskResult {
	budget := TaskBudget{
		IdealWallMs:        task.IdealWallMs,
		MaxReasoningTokens: task.MaxReasoningTokens,
	}

	callCtx, cancel := context.WithTimeout(ctx, time.Duration(task.TimeoutSec)*time.Second)
	defer cancel()

	var msgs []Message
	if strings.TrimSpace(task.System) != "" {
		msgs = append(msgs, Message{Role: "system", Content: task.System})
	}
	msgs = append(msgs, Message{Role: "user", Content: task.Prompt})

	resp, err := client.ChatStream(callCtx, target.EndpointURL, target.APIKey, ChatRequest{
		Model:       target.ModelName,
		Messages:    msgs,
		Temperature: task.Temperature,
		MaxTokens:   task.MaxTokens,
	})
	if err != nil {
		return FinalizeTaskScore(task.ID, task.Name, task.Category, 0, false, task.Weight, "Request failed: "+err.Error(), resp, budget, "HTTP_ERROR")
	}

	passedChecks, totalChecks, extraFlags, detail := evaluateCustomChecks(resp.Content, task.Checks)
	score := 0.0
	passed := false
	if totalChecks == 0 {
		if strings.TrimSpace(resp.Content) != "" {
			score = 100
			passed = true
			detail = "non-empty response (no assertions configured)"
		} else {
			detail = "empty response"
		}
	} else {
		score = float64(passedChecks) / float64(totalChecks) * 100.0
		passed = passedChecks == totalChecks
	}

	return FinalizeTaskScore(task.ID, task.Name, task.Category, score, passed, task.Weight, detail, resp, budget, extraFlags...)
}

func evaluateCustomChecks(content string, checks CustomCheckSet) (passed int, total int, flags []string, detail string) {
	var notes []string

	needJSON := checks.JSON || len(checks.JSONFields) > 0
	var parsedJSON any
	jsonOK := false
	if needJSON {
		total++
		raw := extractJSONObject(content)
		if raw != "" && json.Unmarshal([]byte(raw), &parsedJSON) == nil {
			jsonOK = true
			passed++
		} else {
			flags = append(flags, "SCHEMA_ERROR")
			notes = append(notes, "invalid JSON")
		}
	}

	if len(checks.JSONFields) > 0 {
		keys := make([]string, 0, len(checks.JSONFields))
		for k := range checks.JSONFields {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, path := range keys {
			total++
			want := checks.JSONFields[path]
			if !jsonOK {
				notes = append(notes, fmt.Sprintf("%s: skipped", path))
				continue
			}
			got, ok := lookupJSONPath(parsedJSON, path)
			if ok && looseEqual(got, want) {
				passed++
			} else {
				notes = append(notes, fmt.Sprintf("%s=%v (want %v)", path, got, want))
			}
		}
	}

	for _, sub := range checks.Contains {
		total++
		if strings.Contains(content, sub) {
			passed++
		} else {
			notes = append(notes, fmt.Sprintf("missing %q", sub))
		}
	}

	for _, sub := range checks.NotContains {
		total++
		if !strings.Contains(content, sub) {
			passed++
		} else {
			notes = append(notes, fmt.Sprintf("forbidden %q present", sub))
		}
	}

	for _, pat := range checks.Regex {
		total++
		re, err := regexp.Compile(pat)
		if err != nil {
			notes = append(notes, fmt.Sprintf("bad regex %q", pat))
			continue
		}
		if re.MatchString(content) {
			passed++
		} else {
			notes = append(notes, fmt.Sprintf("regex %q failed", pat))
		}
	}

	if len(notes) == 0 {
		detail = fmt.Sprintf("passed %d/%d assertions", passed, total)
	} else {
		detail = fmt.Sprintf("passed %d/%d (%s)", passed, total, strings.Join(notes, "; "))
	}
	return passed, total, flags, detail
}

func lookupJSONPath(root any, dotPath string) (any, bool) {
	cur := root
	for _, seg := range strings.Split(dotPath, ".") {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		val, exists := m[seg]
		if !exists {
			return nil, false
		}
		cur = val
	}
	return cur, true
}

func looseEqual(got, want any) bool {
	if gf, ok1 := asFloat(got); ok1 {
		if wf, ok2 := asFloat(want); ok2 {
			return math.Abs(gf-wf) <= 1e-6
		}
	}
	return strings.TrimSpace(fmt.Sprint(got)) == strings.TrimSpace(fmt.Sprint(want))
}

func asFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(n), 64)
		return f, err == nil
	default:
		return 0, false
	}
}
