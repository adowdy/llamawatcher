package bench

import (
	"os"
	"path/filepath"
	"strings"
)

// DefaultSampleSuiteYAML is embedded so standalone release binaries can seed an example custom suite.
const DefaultSampleSuiteYAML = `# Copy this file to e.g. my-eval.yaml (any .yaml file without a leading _)
# and click "Reload Suites" in the Tests & Benchmarks tab!

id: my-custom-eval
name: My Custom Agentic & Ops Eval
description: Example custom YAML suite testing domain-specific prompts and strict checks.
category: custom   # "custom" or "rigor" appear on the Pareto chart; "smoke" is excluded from Pareto
estimated_duration: ~30s

tasks:
  - id: sql-injection-fix
    name: Parameterized SQL Fix
    category: code
    weight: 1.5
    temperature: 0.0
    max_tokens: 1500
    timeout_sec: 60
    ideal_wall_ms: 12000
    max_reasoning_tokens: 2000
    system: You are a senior Go security engineer. Be concise and exact.
    prompt: |
      Fix the SQL injection bug below using database/sql placeholders.
      Vulnerable code:
        row := db.QueryRow("SELECT email FROM users WHERE id = " + userID)

      Return ONLY a raw JSON object:
      {"vulnerability": "sql_injection", "fixed_line": "<single fixed Go statement>"}
    checks:
      json: true
      json_fields:
        vulnerability: "sql_injection"
      contains:
        - "QueryRow"
      not_contains:
        - "+ userID"
        - "Sprintf"
      regex:
        - 'QueryRow\([^)]*(\?|\$1)[^)]*,\s*userID\s*\)'
`

// SeedSampleSuiteIfEmpty writes example-custom.yaml.sample when suitesDir exists or can be created and is empty.
func SeedSampleSuiteIfEmpty(suitesDir string) error {
	dir := strings.TrimSpace(suitesDir)
	if dir == "" {
		return nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	if len(entries) > 0 {
		return nil
	}
	return os.WriteFile(filepath.Join(dir, "example-custom.yaml.sample"), []byte(DefaultSampleSuiteYAML), 0o644)
}
