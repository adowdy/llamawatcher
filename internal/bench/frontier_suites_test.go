package bench

import (
	"context"
	"slices"
	"strings"
	"testing"
)

func TestTieredCapabilityScoring(t *testing.T) {
	// Baseline-only (Tier 1 + Tier 2) -> 0..100, MaxIntelligence = 100
	t1 := TaskResult{ID: "t1", Tier: 1, Passed: true, Score: 100, Weight: 1.0, WallTimeMs: 1000}
	t2 := TaskResult{ID: "t2", Tier: 2, Passed: true, Score: 100, Weight: 1.0, WallTimeMs: 1000}
	baseSum := ComputeSummary([]TaskResult{t1, t2})
	if baseSum.Intelligence != 100.0 || baseSum.MaxIntelligence != 100.0 {
		t.Fatalf("expected 100.0/100.0 baseline, got %.1f/%.1f", baseSum.Intelligence, baseSum.MaxIntelligence)
	}

	// Tier 1+2 + Tier 3 -> up to 150.0
	t3Full := TaskResult{ID: "t3", Tier: 3, Passed: true, Score: 100, Weight: 1.5, WallTimeMs: 1000}
	sum150 := ComputeSummary([]TaskResult{t1, t2, t3Full})
	if sum150.Intelligence != 150.0 || sum150.MaxIntelligence != 150.0 {
		t.Fatalf("expected 150.0/150.0 with full Tier 3, got %.1f/%.1f", sum150.Intelligence, sum150.MaxIntelligence)
	}

	// Tier 1+2 + partial Tier 3 + full Tier 4 -> 100 + 25 + 50 = 175 / 200
	t3Half := TaskResult{ID: "t3h", Tier: 3, Passed: false, Score: 50, Weight: 1.0, WallTimeMs: 1000}
	t4Full := TaskResult{ID: "t4", Tier: 4, Passed: true, Score: 100, Weight: 1.5, WallTimeMs: 1000}
	sum200 := ComputeSummary([]TaskResult{t1, t2, t3Half, t4Full})
	if sum200.Intelligence != 175.0 || sum200.MaxIntelligence != 200.0 {
		t.Fatalf("expected 175.0/200.0, got %.1f/%.1f", sum200.Intelligence, sum200.MaxIntelligence)
	}
	if sum200.ValueScore != 175.0 {
		t.Fatalf("expected ValueScore=175.0 with perfect speed/eff, got %.1f", sum200.ValueScore)
	}

	// Standalone Tier 3 run (no baseline tasks) -> 0..100 normalized
	solo3 := ComputeSummary([]TaskResult{t3Half})
	if solo3.Intelligence != 50.0 || solo3.MaxIntelligence != 100.0 {
		t.Fatalf("expected standalone Tier 3 50.0/100.0, got %.1f/%.1f", solo3.Intelligence, solo3.MaxIntelligence)
	}
}

func TestFrontierRaceWorkspaceFailsInitiallyAndPassesFixed(t *testing.T) {
	if findGoBinary() == "" {
		t.Skip("go binary not found")
	}
	files := buildRaceBugfixFiles()
	passed, out := runMetricsGoTest(context.Background(), files)
	if passed {
		t.Fatalf("expected initial buggy metricsapp workspace to fail, got pass:\n%s", out)
	}

	// Apply clean reference fixes to store.go and aggregator.go.
	files["store.go"] = `package metricsapp

import "sync"

type MetricStats struct {
	Count int
	Sum   int
	P95   int
}

type Store struct {
	mu      sync.Mutex
	samples map[string][]int
}

func NewStore() *Store {
	return &Store{samples: make(map[string][]int)}
}

func (s *Store) Record(metric string, val int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.samples[metric] = append(s.samples[metric], val)
}

func (s *Store) summaryLocked() map[string]MetricStats {
	out := make(map[string]MetricStats, len(s.samples))
	for k, vals := range s.samples {
		sum := 0
		for _, v := range vals {
			sum += v
		}
		out[k] = MetricStats{
			Count: len(vals),
			Sum:   sum,
			P95:   P95(vals),
		}
	}
	return out
}

func (s *Store) Summary() map[string]MetricStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.summaryLocked()
}

func (s *Store) SnapshotAndReset() map[string]MetricStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	snap := s.summaryLocked()
	s.samples = make(map[string][]int)
	return snap
}
`
	files["aggregator.go"] = `package metricsapp

import (
	"math"
	"slices"
	"sort"
)

func P95(samples []int) int {
	if len(samples) == 0 {
		return 0
	}
	cp := slices.Clone(samples)
	sort.Ints(cp)
	idx := int(math.Ceil(0.95*float64(len(cp)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(cp) {
		idx = len(cp) - 1
	}
	return cp[idx]
}
`
	passed, out = runMetricsGoTest(context.Background(), files)
	if !passed {
		t.Fatalf("expected fixed metricsapp workspace to pass, got:\n%s", out)
	}
}

func TestFrontierAlgoSchedulerReferenceSolution(t *testing.T) {
	goBin := findGoBinary()
	if goBin == "" {
		t.Skip("go binary not found")
	}

	refCode := `package dagsched

import (
	"errors"
	"slices"
)

type Task struct {
	ID       string
	Priority int
	Deps     []string
}

var ErrCycle = errors.New("cycle detected")
var ErrUnknownDep = errors.New("unknown dependency")
var ErrDuplicateTask = errors.New("duplicate task id")

type prepared struct {
	prio  map[string]int
	deps  map[string][]string
	users map[string][]string
	indeg map[string]int
}

func prepare(tasks []Task) (*prepared, error) {
	p := &prepared{
		prio:  make(map[string]int, len(tasks)),
		deps:  make(map[string][]string, len(tasks)),
		users: make(map[string][]string, len(tasks)),
		indeg: make(map[string]int, len(tasks)),
	}
	for _, t := range tasks {
		if _, exists := p.prio[t.ID]; exists {
			return nil, ErrDuplicateTask
		}
		p.prio[t.ID] = t.Priority
	}
	for _, t := range tasks {
		seen := make(map[string]struct{}, len(t.Deps))
		for _, d := range t.Deps {
			if _, ok := p.prio[d]; !ok {
				return nil, ErrUnknownDep
			}
			if _, dup := seen[d]; dup {
				continue
			}
			seen[d] = struct{}{}
			p.deps[t.ID] = append(p.deps[t.ID], d)
			p.users[d] = append(p.users[d], t.ID)
			p.indeg[t.ID]++
		}
	}
	return p, nil
}

func Schedule(tasks []Task) ([]string, error) {
	if len(tasks) == 0 {
		return nil, nil
	}
	p, err := prepare(tasks)
	if err != nil {
		return nil, err
	}
	var ready []string
	for id := range p.prio {
		if p.indeg[id] == 0 {
			ready = append(ready, id)
		}
	}
	out := make([]string, 0, len(tasks))
	for len(ready) > 0 {
		slices.SortFunc(ready, func(a, b string) int {
			if p.prio[a] != p.prio[b] {
				return p.prio[b] - p.prio[a]
			}
			return stringsCompare(a, b)
		})
		cur := ready[0]
		ready = ready[1:]
		out = append(out, cur)
		for _, nxt := range p.users[cur] {
			p.indeg[nxt]--
			if p.indeg[nxt] == 0 {
				ready = append(ready, nxt)
			}
		}
	}
	if len(out) != len(tasks) {
		return nil, ErrCycle
	}
	return out, nil
}

func ParallelWaves(tasks []Task) ([][]string, error) {
	if len(tasks) == 0 {
		return nil, nil
	}
	p, err := prepare(tasks)
	if err != nil {
		return nil, err
	}
	var frontier []string
	for id := range p.prio {
		if p.indeg[id] == 0 {
			frontier = append(frontier, id)
		}
	}
	var waves [][]string
	processed := 0
	for len(frontier) > 0 {
		slices.SortFunc(frontier, func(a, b string) int {
			if p.prio[a] != p.prio[b] {
				return p.prio[b] - p.prio[a]
			}
			return stringsCompare(a, b)
		})
		waves = append(waves, frontier)
		processed += len(frontier)
		var nextFrontier []string
		for _, cur := range frontier {
			for _, nxt := range p.users[cur] {
				p.indeg[nxt]--
				if p.indeg[nxt] == 0 {
					nextFrontier = append(nextFrontier, nxt)
				}
			}
		}
		frontier = nextFrontier
	}
	if processed != len(tasks) {
		return nil, ErrCycle
	}
	return waves, nil
}

func stringsCompare(a, b string) int {
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}
`
	cmdCtx := context.Background()
	buggyFiles := map[string]string{
		"go.mod": "module dagsched\n\ngo 1.22\n",
		"scheduler.go": `package dagsched
import "errors"
type Task struct { ID string; Priority int; Deps []string }
var ErrCycle = errors.New("cycle detected")
var ErrUnknownDep = errors.New("unknown dependency")
var ErrDuplicateTask = errors.New("duplicate task id")
func Schedule(tasks []Task) ([]string, error) { return nil, nil }
func ParallelWaves(tasks []Task) ([][]string, error) { return nil, nil }
`,
		"scheduler_test.go": hiddenDagSchedTests,
	}
	if buggyPass, _ := runMetricsGoTest(cmdCtx, buggyFiles); buggyPass {
		t.Fatal("expected buggy stub dagsched to fail hidden tests")
	}

	files := map[string]string{
		"go.mod":            "module dagsched\n\ngo 1.22\n",
		"scheduler.go":      refCode,
		"scheduler_test.go": hiddenDagSchedTests,
	}
	passed, out := runMetricsGoTest(cmdCtx, files)
	if !passed {
		t.Fatalf("reference dagsched implementation failed hidden tests:\n%s", out)
	}
	// Verify all 12 test functions exist in hiddenDagSchedTests.
	if n := strings.Count(hiddenDagSchedTests, "\nfunc Test"); n != 12 {
		t.Fatalf("expected 12 hidden tests in hiddenDagSchedTests, found %d", n)
	}
}

func TestDeepContextSkipsWhenContextTooSmall(t *testing.T) {
	suite := &DeepContextSuite{}
	res32k, err := suite.Run(context.Background(), NewClient(), Target{ContextSize: 32768}, nil)
	if err != nil {
		t.Fatalf("unexpected error for 32K target: %v", err)
	}
	if len(res32k) != 2 {
		t.Fatalf("expected 2 results, got %d", len(res32k))
	}
	for _, r := range res32k {
		if r.Passed || r.Tier != 4 || !strings.Contains(r.Detail, "requires per-slot context_size >=") || !slices.Contains(r.Flags, "CONTEXT_LIMIT") {
			t.Fatalf("expected clean Tier 4 CONTEXT_LIMIT failure on 32K target, got %+v", r)
		}
	}

	// Verify 65536 fails 112K task with CONTEXT_LIMIT cleanly without touching network.
	d := &DeepContextSuite{}
	r112 := d.runDeepBilling112K(context.Background(), NewClient(), Target{ContextSize: 65536, EndpointURL: "http://127.0.0.1:1"})
	if r112.Passed || !strings.Contains(r112.Detail, "requires per-slot context_size >= 131072") || !slices.Contains(r112.Flags, "CONTEXT_LIMIT") {
		t.Fatalf("expected 112K task CONTEXT_LIMIT failure on 65K ctx, got %+v", r112)
	}
}
