package recommend

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adowdy/llamawatcher/internal/bench"
	"github.com/adowdy/llamawatcher/internal/config"
	"gopkg.in/yaml.v3"
)

const (
	SlotIntelligence        = "intelligence"
	SlotContext             = "context"
	SlotSpeed               = "speed"
	SlotSubagent            = "subagent"
	SlotPair                = "pair"
	VariantBaseline64K      = "baseline_64k"
	VariantHighIntel32K     = "high_intelligence_32k"
	VariantFloor32K         = "floor_32k"
	VariantSubagent32K      = "subagent_32k"
	VariantPair             = "pair"
	BaselineMinContext      = 65536
	HighContextTarget       = 131072
	FloorMinContext         = 32768
	DefaultBaselineParallel = 1
)

// SolveOptions customizes the hybrid fit solver for a user request.
type SolveOptions struct {
	Engine        string `json:"engine,omitempty"`         // llama.cpp | basalt | strata (empty -> caps.RecommendedEngine)
	IncludeVision   bool     `json:"include_vision,omitempty"`    // Include mmproj/vision sidecar in VRAM budget
	ModelsDir       string   `json:"models_dir,omitempty"`        // Primary models directory to detect already-downloaded local weights
	ExtraModelsDirs []string `json:"extra_models_dirs,omitempty"` // Additional model library folders scanned for existing local weights
	RuntimeDir      string   `json:"runtime_dir,omitempty"`       // Preferred installed runtime_dir for the target engine
	Port          int    `json:"port,omitempty"`           // Default 8080
}

// MemoryBreakdown shows the transparent deterministic resource calculation behind a recommendation.
type MemoryBreakdown struct {
	GPUWeightsMiB      int    `json:"gpu_weights_mib"`
	KVCacheMiB         int    `json:"kv_cache_mib"`
	MMProjMiB          int    `json:"mmproj_mib,omitempty"`
	RuntimeOverheadMiB int    `json:"runtime_overhead_mib"`
	TotalEstVRAMMiB    int    `json:"total_est_vram_mib"`
	UsableVRAMMiB      int    `json:"usable_vram_mib"`
	VRAMHeadroomMiB    int    `json:"vram_headroom_mib"`
	EstRAMMiB          int    `json:"est_ram_mib"`
	UsableRAMMiB       int    `json:"usable_ram_mib"`
	FitsInVRAM         bool   `json:"fits_in_vram"`
	UsesRAMOffload     bool   `json:"uses_ram_offload,omitempty"`
	Summary            string `json:"summary"`
}

// Recommendation is one solved, ready-to-download and ready-to-run model+quant+context configuration.
type Recommendation struct {
	Slot                  string             `json:"slot"` // flagship | fast | specialist
	SlotTitle             string             `json:"slot_title"`
	Variant               string             `json:"variant"` // baseline_64k | high_intelligence_32k | floor_32k
	VariantLabel          string             `json:"variant_label"`
	VariantIntent         string             `json:"variant_intent"`
	Engine                string             `json:"engine"`
	ModelID               string             `json:"model_id"`
	ModelName             string             `json:"model_name"`
	Family                string             `json:"family"`
	Architecture          string             `json:"architecture"`
	IntelligenceTier      int                `json:"intelligence_tier"`
	Summary               string             `json:"summary"`
	Quant                 QuantOption        `json:"quant"`
	ContextSize           int                `json:"context_size"`
	KVDtype               string             `json:"kv_dtype"`
	Parallel              int                `json:"parallel"`
	IncludeVision         bool               `json:"include_vision"`
	MMProj                *MMProjSpec        `json:"mmproj,omitempty"`
	Memory                MemoryBreakdown    `json:"memory"`
	LocalModelPath        string             `json:"local_model_path,omitempty"`
	LocalMMProjPath       string             `json:"local_mmproj_path,omitempty"`
	AlreadyDownloaded     bool               `json:"already_downloaded"`
	SuggestedConfigID     string             `json:"suggested_config_id"`
	SuggestedConfigName   string             `json:"suggested_config_name"`
	FitRationale          string             `json:"fit_rationale"`
	EstimatedNote         string             `json:"estimated_note,omitempty"`
	YAML                  string             `json:"yaml"`
	VerifiedBenchmark     *VerifiedBenchmark `json:"verified_benchmark,omitempty"`
	ShortContextAlternate *Recommendation    `json:"short_context_alternate,omitempty"`
	PairCompanion         *Recommendation    `json:"pair_companion,omitempty"`
}

// SolveResponse bundles the detected hardware profile, engine recommendation, and up to 3 curated slots.
type SolveResponse struct {
	Profile           SystemCapabilities `json:"profile"`
	SelectedEngine    string             `json:"selected_engine"`
	EngineNotice      string             `json:"engine_notice,omitempty"`
	CatalogVersion    int                `json:"catalog_version"`
	CatalogUpdatedAt  string             `json:"catalog_updated_at"`
	Recommendations   []Recommendation   `json:"recommendations"`
	IncludeVision     bool               `json:"include_vision"`
}

// Solve runs the hybrid lookup + deterministic memory-compute fit solver for the selected engine.
func Solve(cat *Catalog, caps SystemCapabilities, opts SolveOptions) SolveResponse {
	explicitEngine := strings.TrimSpace(opts.Engine) != ""
	selectedEngine := config.NormalizeEngine(opts.Engine)
	if !explicitEngine {
		selectedEngine = caps.RecommendedEngine
		if selectedEngine == "" {
			selectedEngine = config.EngineLlamaCpp
		}
	}
	port := opts.Port
	if port <= 0 {
		port = 8080
	}

	resp := SolveResponse{
		Profile:          caps,
		SelectedEngine:   selectedEngine,
		CatalogVersion:   cat.SchemaVersion,
		CatalogUpdatedAt: cat.UpdatedAt,
		IncludeVision:    opts.IncludeVision,
	}

	if selectedEngine == config.EngineBasalt && (caps.TargetGPU == nil || !caps.TargetGPU.Blackwell) {
		resp.EngineNotice = "Basalt requires an NVIDIA Blackwell (RTX 50-series / SM 120+) GPU. Showing Blackwell picks for reference; switch to llama.cpp or Strata to run on this host."
	}

	// Build candidate pool:
	// - Explicit engine override (?engine=...): restrict strictly to that engine.
	// - Default unified mode (empty opts.Engine): let ALL eligible engines compete head-to-head
	//   for each slot (dense vs MoE, Basalt vs Strata vs llama.cpp) based on real hardware fit.
	candidatePool := make([]CatalogModel, 0, len(cat.Models))
	if explicitEngine {
		for _, m := range cat.Models {
			if m.Engine == selectedEngine {
				candidatePool = append(candidatePool, m)
			}
		}
	} else {
		eligibleSet := eligibleEngineSet(caps)
		for _, m := range cat.Models {
			if eligibleSet[m.Engine] {
				candidatePool = append(candidatePool, m)
			}
		}
	}

	usedModelIDs := map[string]bool{}
	usedBaseModels := map[string]bool{}

	// Slot 1: Best Intelligence (>=64K baseline, 32K floor on tight 8 GB cards) with decent token speed.
	slot1, ok1 := pickBestForSlot(candidatePool, caps, opts, SlotIntelligence, BaselineMinContext, usedModelIDs, usedBaseModels)
	if !ok1 {
		slot1, ok1 = pickBestForSlot(candidatePool, caps, opts, SlotIntelligence, FloorMinContext, usedModelIDs, usedBaseModels)
	}
	if ok1 {
		slot1.Slot = SlotIntelligence
		slot1.SlotTitle = "Slot 1 · Best Intelligence"
		if slot1.ContextSize >= BaselineMinContext {
			slot1.VariantIntent = "Best overall intelligence and speed balance at ≥64K harness context (parallel: 1)."
		}
		usedModelIDs[slot1.ModelID] = true
		usedBaseModels[baseModelKey(slot1.ModelID)] = true

		if slot1.ContextSize >= BaselineMinContext {
			if alt, hasAlt := pickStronger32KAlternate(candidatePool, slot1, caps, opts); hasAlt {
				alt.Slot = SlotIntelligence
				alt.SlotTitle = "Slot 1 · Best Intelligence"
				alt.Variant = VariantHighIntel32K
				alt.VariantLabel = "32K High-Intelligence / One-Shot"
				alt.VariantIntent = fmt.Sprintf("Shrinks context from %dK -> 32K to unlock %s (%s) for higher-accuracy 1-shot or short-chain tasks.",
					slot1.ContextSize/1024, alt.ModelName, alt.Quant.ID)
				alt.SuggestedConfigID = config.SlugifyID(fmt.Sprintf("%s-%s-%s-32k", alt.Engine, alt.ModelName, alt.Quant.ID))
				alt.SuggestedConfigName = fmt.Sprintf("%s (%s · 32K High-Intel)", alt.ModelName, alt.Quant.ID)
				alt.YAML = RenderRecommendedYAML(alt, caps, opts.RuntimeDir, port)
				slot1.ShortContextAlternate = &alt
			}
		}

		slot1.YAML = RenderRecommendedYAML(slot1, caps, opts.RuntimeDir, port)
		resp.Recommendations = append(resp.Recommendations, slot1)
		if !explicitEngine {
			resp.SelectedEngine = slot1.Engine
		}
	}

	// Slot 2: High Context (128K+ target; falls back to 64K+ on 8 GB cards where Slot 1 dropped to 32K).
	slot2, ok2 := pickBestForSlot(candidatePool, caps, opts, SlotContext, HighContextTarget, usedModelIDs, usedBaseModels)
	if !ok2 {
		slot2, ok2 = pickBestForSlot(candidatePool, caps, opts, SlotContext, BaselineMinContext, usedModelIDs, usedBaseModels)
	}
	if !ok2 {
		slot2, ok2 = pickBestForSlot(candidatePool, caps, opts, SlotContext, FloorMinContext, usedModelIDs, usedBaseModels)
	}
	if ok2 {
		slot2.Slot = SlotContext
		slot2.SlotTitle = fmt.Sprintf("Slot 2 · High Context (%dK)", slot2.ContextSize/1024)
		slot2.VariantIntent = fmt.Sprintf("Maximizes practical intelligence at %dK context for long multi-step coding and agentic chains (parallel: 1).", slot2.ContextSize/1024)
		usedModelIDs[slot2.ModelID] = true
		usedBaseModels[baseModelKey(slot2.ModelID)] = true
		slot2.YAML = RenderRecommendedYAML(slot2, caps, opts.RuntimeDir, port)
		resp.Recommendations = append(resp.Recommendations, slot2)
	}

	// Slot 3: Max Speed (sacrifices the least intelligence for vastly faster prefill/decode — only if applicable!).
	slot3, ok3 := pickBestForSlot(candidatePool, caps, opts, SlotSpeed, BaselineMinContext, usedModelIDs, usedBaseModels)
	if !ok3 {
		slot3, ok3 = pickBestForSlot(candidatePool, caps, opts, SlotSpeed, FloorMinContext, usedModelIDs, usedBaseModels)
	}
	if ok3 && isMeaningfullyFasterSpeedSlot(slot3, resp.Recommendations, cat, caps) {
		slot3.Slot = SlotSpeed
		slot3.SlotTitle = "Slot 3 · Max Speed"
		slot3.VariantIntent = "Sacrifices the least intelligence for noticeably faster prefill and decode throughput (parallel: 1)."
		slot3.YAML = RenderRecommendedYAML(slot3, caps, opts.RuntimeDir, port)
		resp.Recommendations = append(resp.Recommendations, slot3)
	} else if ok2 && ok1 && estimateSpeedMetric(slot2, cat, caps) >= estimateSpeedMetric(slot1, cat, caps)*1.20 {
		// Slot 2 already delivers peak speed alongside high context (e.g. Qwen4-35B MoE vs dense Glimmer 30B);
		// label it transparently instead of padding with a slower/weaker 3rd card.
		lastIdx := len(resp.Recommendations) - 1
		resp.Recommendations[lastIdx].SlotTitle = fmt.Sprintf("Slot 2 · High Context (%dK) & Max Speed", slot2.ContextSize/1024)
		resp.Recommendations[lastIdx].VariantIntent = fmt.Sprintf("Combines %dK context with peak MoE prefill/decode speed at minimal intelligence sacrifice (parallel: 1).", slot2.ContextSize/1024)
	}

	// Slot 4: Best Subagent (Standalone / Cloud-Paired, 32K scoped context).
	// Uses the FULL GPU memory budget (zero co-residency tax) so a frontier cloud model (Claude / Gemini / Codex)
	// gets the fastest, most reliable local subtask completer your hardware can run.
	if sub, ok4 := pickBestSubagent(candidatePool, caps, opts, port); ok4 {
		resp.Recommendations = append(resp.Recommendations, sub)
	}

	// Slot 5: Dual-Model Pair (Single Managed RunConfig = Local Planner + Co-Resident 32K Subagent).
	// Only surfaced on rigs with enough remaining VRAM/unified memory alongside Slot 1 (>=4.3 GiB)
	// so neither Slot 1 nor Slot 4 is compromised by splitting the memory pool.
	if !explicitEngine && ok1 {
		if pairRec, ok5 := pickBestPair(candidatePool, caps, opts, slot1, port); ok5 {
			resp.Recommendations = append(resp.Recommendations, pairRec)
		}
	}

	return resp
}

func eligibleEngineSet(caps SystemCapabilities) map[string]bool {
	set := map[string]bool{}
	for _, e := range caps.EligibleEngines {
		norm := config.NormalizeEngine(e)
		if norm == config.EngineBasalt {
			if caps.TargetGPU == nil || !caps.TargetGPU.Blackwell || caps.TargetGPU.TotalVRAMMiB < 14*1024 {
				continue
			}
		}
		set[norm] = true
	}
	if len(set) == 0 {
		set[config.EngineLlamaCpp] = true
	}
	return set
}

func baseModelKey(modelID string) string {
	low := strings.ToLower(strings.TrimSpace(modelID))
	for _, prefix := range []string{"basalt-", "llamacpp-", "strata-"} {
		if strings.HasPrefix(low, prefix) {
			return strings.TrimPrefix(low, prefix)
		}
	}
	return low
}

type scoredCandidate struct {
	rec   Recommendation
	score float64
}

func pickBestForSlot(pool []CatalogModel, caps SystemCapabilities, opts SolveOptions, slot string, minCtx int, excludeModels map[string]bool, excludeBaseModels map[string]bool) (Recommendation, bool) {
	var best *scoredCandidate
	for _, m := range pool {
		if excludeModels[m.ID] || excludeBaseModels[baseModelKey(m.ID)] {
			continue
		}
		for _, q := range m.Quants {
			cand, ok := evaluateCandidate(m, q, caps, opts, minCtx, 0)
			if !ok {
				continue
			}
			var sc float64
			switch slot {
			case SlotContext:
				sc = rankForContext(m, q, cand, caps)
			case SlotSpeed:
				sc = rankForSpeed(m, q, cand, caps)
			default:
				sc = rankForIntelligence(m, q, cand, caps)
			}
			if best == nil || sc > best.score {
				cp := cand
				best = &scoredCandidate{rec: cp, score: sc}
			}
		}
	}
	if best == nil {
		return Recommendation{}, false
	}
	return best.rec, true
}

func pickStronger32KAlternate(pool []CatalogModel, baseline Recommendation, caps SystemCapabilities, opts SolveOptions) (Recommendation, bool) {
	var best *scoredCandidate
	for _, m := range pool {
		for _, q := range m.Quants {
			// Must be genuinely higher intelligence tier OR same model with meaningfully higher quant quality rank.
			isSmarterModel := m.IntelligenceTier > baseline.IntelligenceTier
			isHigherQuant := m.ID == baseline.ModelID && q.QualityRank >= baseline.Quant.QualityRank+4
			if !isSmarterModel && !isHigherQuant {
				continue
			}
			// Only advertise as a 32K alternate if it did NOT already fit at the baseline's full context size.
			if _, fitsBaselineCtx := evaluateCandidate(m, q, caps, opts, baseline.ContextSize, 0); fitsBaselineCtx {
				continue
			}
			cand, ok := evaluateCandidate(m, q, caps, opts, FloorMinContext, FloorMinContext)
			if !ok {
				continue
			}
			sc := float64(m.IntelligenceTier)*1000.0 + float64(q.QualityRank)*10.0 + engineSpeedBonus(m, caps)
			if q.Q4SweetSpot {
				sc += 40.0
			}
			if best == nil || sc > best.score {
				cp := cand
				best = &scoredCandidate{rec: cp, score: sc}
			}
		}
	}
	if best == nil {
		return Recommendation{}, false
	}
	return best.rec, true
}

func pickBestSubagent(pool []CatalogModel, caps SystemCapabilities, opts SolveOptions, port int) (Recommendation, bool) {
	var best *scoredCandidate
	for _, m := range pool {
		// Heavy dense models (>14B active) are Planner-class, not fast lightweight subagent workers.
		if m.Architecture == "dense" && m.ActiveParamsB > 14.0 {
			continue
		}
		// Skip giant multi-shard RAM-streamed frontier models (e.g. 120B/400B) for fast discrete subtask work.
		if m.TotalParamsB >= 80.0 {
			continue
		}
		for _, q := range m.Quants {
			// Enforce 32K scoped context window for fast, low-clutter discrete coding/tool subtasks.
			cand, ok := evaluateCandidate(m, q, caps, opts, FloorMinContext, FloorMinContext)
			if !ok {
				continue
			}
			sc := rankForSubagent(m, q, cand, caps)
			if best == nil || sc > best.score {
				cp := cand
				best = &scoredCandidate{rec: cp, score: sc}
			}
		}
	}
	if best == nil {
		return Recommendation{}, false
	}
	sub := best.rec
	sub.Slot = SlotSubagent
	sub.SlotTitle = "Slot 4 · Best Subagent (32K · Cloud-Paired)"
	sub.Variant = VariantSubagent32K
	sub.VariantLabel = "32K Standalone Subagent Worker"
	sub.VariantIntent = "Uses your full GPU as a fast, reliable 32K subtask completer for a frontier cloud planner (file scans, JSON extraction, focused edits; parallel: 1 baseline — 32K KV leaves room to bump parallel in YAML)."
	sub.SuggestedConfigID = config.SlugifyID(fmt.Sprintf("%s-%s-%s-subagent-32k", sub.Engine, sub.ModelName, sub.Quant.ID))
	sub.SuggestedConfigName = fmt.Sprintf("%s (%s · Subagent 32K)", sub.ModelName, sub.Quant.ID)
	sub.FitRationale = fmt.Sprintf("Full-GPU 32K scoped subagent (%s, %s KV): maximizes discrete tool-calling reliability and decode speed when directed by a frontier cloud planner.", sub.Engine, sub.KVDtype)
	sub.YAML = RenderRecommendedYAML(sub, caps, opts.RuntimeDir, port)
	return sub, true
}

func rankForSubagent(m CatalogModel, q QuantOption, rec Recommendation, caps SystemCapabilities) float64 {
	activeB := m.ActiveParamsB
	if activeB <= 0 {
		activeB = 8.0
	}
	// Balance reliability ("just smart enough for clean tool/JSON execution") with peak decode/prefill throughput.
	score := float64(m.IntelligenceTier) * 580.0
	score += (900.0 / math.Max(activeB, 3.0)) * 2.0
	score += engineSpeedBonus(m, caps) + quantHardwareAdjustment(m, q, caps)

	// Avoid <=2.5B ultra-light models for orchestration unless nothing more reliable fits.
	if activeB <= 2.5 {
		score -= 700.0
	}

	if rec.Memory.FitsInVRAM {
		score += 240.0
	} else if rec.Memory.UsesRAMOffload {
		score -= 120.0
	}

	// Ground subagent reliability directly in calibrated benchmark results whenever available:
	// reward high IQ, clean efficiency, and speed; penalize schema/loop failures that break tool-calling harnesses.
	if rec.VerifiedBenchmark != nil {
		vb := rec.VerifiedBenchmark
		score += vb.Intelligence * 10.0
		score += vb.Efficiency * 160.0
		score += math.Min(vb.AvgGenTPS, 800.0) * 0.45
		for _, fl := range vb.Flags {
			switch strings.ToUpper(fl) {
			case "SCHEMA_ERROR":
				score -= 180.0
			case "LOOP":
				score -= 260.0
			case "OVERTHINK":
				score -= 80.0
			}
		}
	}

	if q.Q4SweetSpot {
		score += 80.0
	}
	score += float64(q.QualityRank) * 2.5
	return score
}

func pickBestPair(pool []CatalogModel, caps SystemCapabilities, opts SolveOptions, planner Recommendation, port int) (Recommendation, bool) {
	usableVRAM := caps.Headroom.UsableVRAMMiB
	usableRAM := caps.Headroom.UsableRAMMiB
	if caps.UnifiedMemory {
		if usableVRAM <= 0 {
			usableVRAM = usableRAM
		}
		usableRAM = usableVRAM
	}
	if usableVRAM <= 0 {
		return Recommendation{}, false
	}

	remVRAM := usableVRAM - planner.Memory.TotalEstVRAMMiB
	remRAM := usableRAM - planner.Memory.EstRAMMiB
	if caps.UnifiedMemory {
		remRAM = remVRAM
	}
	// Require >=4.3 GiB remaining VRAM so the co-resident subagent is a genuinely capable 4B+ model, not a 2B toy.
	if remVRAM < 4400 || (!caps.UnifiedMemory && remRAM < 1024) {
		return Recommendation{}, false
	}

	coCaps := caps
	coCaps.Headroom.UsableVRAMMiB = remVRAM
	coCaps.Headroom.UsableRAMMiB = remRAM

	plannerBase := baseModelKey(planner.ModelID)
	var best *scoredCandidate
	for _, m := range pool {
		if m.ID == planner.ModelID || baseModelKey(m.ID) == plannerBase {
			continue
		}
		if m.Architecture == "dense" && m.ActiveParamsB > 14.0 {
			continue
		}
		if m.TotalParamsB >= 80.0 {
			continue
		}
		for _, q := range m.Quants {
			cand, ok := evaluateCandidate(m, q, coCaps, opts, FloorMinContext, FloorMinContext)
			if !ok {
				continue
			}
			// Require 100% VRAM residency on discrete GPUs so the co-resident subagent never competes for PCIe/RAM.
			if !cand.Memory.FitsInVRAM && !caps.UnifiedMemory {
				continue
			}
			sc := rankForCoResidentSubagent(m, q, cand, coCaps)
			if best == nil || sc > best.score {
				cp := cand
				best = &scoredCandidate{rec: cp, score: sc}
			}
		}
	}
	if best == nil {
		return Recommendation{}, false
	}

	sub := best.rec
	sub.Slot = SlotSubagent
	sub.Variant = VariantSubagent32K
	sub.VariantLabel = "32K Co-Resident Subagent"

	combinedVRAM := planner.Memory.TotalEstVRAMMiB + sub.Memory.TotalEstVRAMMiB
	combinedRAM := planner.Memory.EstRAMMiB + sub.Memory.EstRAMMiB
	if caps.UnifiedMemory {
		combinedRAM = combinedVRAM
	}
	headroom := usableVRAM - combinedVRAM

	pair := planner
	pair.Slot = SlotPair
	pair.SlotTitle = "Slot 5 · Dual-Model Pair (Planner + Subagent)"
	pair.Variant = VariantPair
	pair.VariantLabel = "Co-Resident Planner + 32K Subagent (Single Endpoint)"
	pair.VariantIntent = fmt.Sprintf("Manages BOTH %s (alias: planner) and %s (alias: subagent, 32K) in ONE RunConfig behind LlamaWatcher's built-in Pair Mux proxy — zero Hermes provider changes needed.",
		planner.ModelName, sub.ModelName)
	pair.ShortContextAlternate = nil
	pair.AlreadyDownloaded = planner.AlreadyDownloaded && sub.AlreadyDownloaded
	pair.SuggestedConfigID = config.SlugifyID(fmt.Sprintf("pair-%s-%s", baseModelKey(planner.ModelID), baseModelKey(sub.ModelID)))
	pair.SuggestedConfigName = fmt.Sprintf("Pair: %s + %s (32K)", shortModelLabel(planner.ModelName), shortModelLabel(sub.ModelName))
	pair.Memory = MemoryBreakdown{
		GPUWeightsMiB:      planner.Memory.GPUWeightsMiB + sub.Memory.GPUWeightsMiB,
		KVCacheMiB:         planner.Memory.KVCacheMiB + sub.Memory.KVCacheMiB,
		MMProjMiB:          planner.Memory.MMProjMiB + sub.Memory.MMProjMiB,
		RuntimeOverheadMiB: planner.Memory.RuntimeOverheadMiB + sub.Memory.RuntimeOverheadMiB,
		TotalEstVRAMMiB:    combinedVRAM,
		UsableVRAMMiB:      usableVRAM,
		VRAMHeadroomMiB:    headroom,
		EstRAMMiB:          combinedRAM,
		UsableRAMMiB:       usableRAM,
		FitsInVRAM:         planner.Memory.FitsInVRAM && sub.Memory.FitsInVRAM,
		UsesRAMOffload:     planner.Memory.UsesRAMOffload || sub.Memory.UsesRAMOffload,
		Summary: fmt.Sprintf("Combined %.1f / %.1f GiB usable VRAM (Planner %.1f + Subagent %.1f GiB, %.1f GiB headroom)",
			float64(combinedVRAM)/1024.0, float64(usableVRAM)/1024.0,
			float64(planner.Memory.TotalEstVRAMMiB)/1024.0, float64(sub.Memory.TotalEstVRAMMiB)/1024.0,
			float64(headroom)/1024.0),
	}
	pair.FitRationale = fmt.Sprintf("Co-resident Pair Mux (%s planner + %s 32K subagent): combined %.1f / %.1f GiB usable VRAM behind one OpenAI endpoint (model aliases: planner, subagent).",
		planner.Engine, sub.Engine, float64(combinedVRAM)/1024.0, float64(usableVRAM)/1024.0)

	subCopy := sub
	pair.PairCompanion = &subCopy
	pair.YAML = RenderPairYAML(pair, subCopy, caps, opts.RuntimeDir, "", port)
	return pair, true
}

func rankForCoResidentSubagent(m CatalogModel, q QuantOption, rec Recommendation, remCaps SystemCapabilities) float64 {
	activeB := m.ActiveParamsB
	if activeB <= 0 {
		activeB = 8.0
	}
	score := float64(m.IntelligenceTier) * 420.0
	score += (900.0 / math.Max(activeB, 3.0)) * 2.1
	score += engineSpeedBonus(m, remCaps) + quantHardwareAdjustment(m, q, remCaps)

	if activeB <= 2.5 {
		score -= 800.0
	}
	if rec.Memory.FitsInVRAM {
		score += 260.0
	}

	// Reward comfortable spare dual-server headroom (safer CUDA allocator margin when two servers share one GPU).
	spareGiB := float64(remCaps.Headroom.UsableVRAMMiB-rec.Memory.TotalEstVRAMMiB) / 1024.0
	if spareGiB >= 4.0 {
		score += 180.0
	} else if spareGiB >= 2.0 {
		score += 80.0
	}

	// Ground strongly in real measured reliability, efficiency, and tok/s so verified fast/clean workers
	// (e.g. Gemma 4 E4B: 54.8 IQ, 223 t/s, 4.2 GiB) win over tighter lower-scoring models (Gemma 4 12B: 46.5 IQ, 136 t/s, 8.0 GiB).
	if rec.VerifiedBenchmark != nil {
		vb := rec.VerifiedBenchmark
		score += vb.Intelligence * 14.0
		score += vb.Efficiency * 220.0
		score += math.Min(vb.AvgGenTPS, 800.0) * 0.75
		for _, fl := range vb.Flags {
			switch strings.ToUpper(fl) {
			case "SCHEMA_ERROR":
				score -= 160.0
			case "LOOP":
				score -= 260.0
			case "OVERTHINK":
				score -= 90.0
			}
		}
	}

	if q.Q4SweetSpot {
		score += 60.0
	}
	return score
}

func shortModelLabel(name string) string {
	if idx := strings.Index(name, " ("); idx > 0 {
		return strings.TrimSpace(name[:idx])
	}
	return strings.TrimSpace(name)
}

// isMeaningfullyFasterSpeedSlot checks the "if applicable" rule for Slot 3:
// only show a dedicated Max Speed card when it is meaningfully faster than EVERY already-selected slot
// (so we never display a slower & weaker card labeled "Max Speed").
func isMeaningfullyFasterSpeedSlot(cand Recommendation, existing []Recommendation, cat *Catalog, caps SystemCapabilities) bool {
	if len(existing) == 0 {
		return true
	}
	candSpeed := estimateSpeedMetric(cand, cat, caps)
	maxExistingSpeed := 0.0
	for _, e := range existing {
		if s := estimateSpeedMetric(e, cat, caps); s > maxExistingSpeed {
			maxExistingSpeed = s
		}
	}
	return candSpeed >= maxExistingSpeed*1.20
}

func estimateSpeedMetric(rec Recommendation, cat *Catalog, caps SystemCapabilities) float64 {
	// Look up active parameter count from catalog for consistent cross-model comparison.
	activeB := 12.0
	for _, m := range cat.Models {
		if m.ID == rec.ModelID && m.ActiveParamsB > 0 {
			activeB = m.ActiveParamsB
			break
		}
	}
	// On an RTX 5090 (where our calibration benchmarks were measured directly), anchor directly on measured tok/s
	// when available (e.g., Basalt Qwen4 791 vs Glimmer 599 vs Gemma 26B 563).
	if caps.TargetGPU != nil && caps.TargetGPU.Blackwell && caps.TargetGPU.TotalVRAMMiB >= 28*1024 &&
		rec.VerifiedBenchmark != nil && rec.VerifiedBenchmark.AvgGenTPS > 0 {
		return rec.VerifiedBenchmark.AvgGenTPS
	}
	base := 1000.0 / math.Max(activeB, 1.5)
	switch rec.Engine {
	case config.EngineBasalt:
		base *= 2.4 // Native Blackwell NVFP4 + built-in MTP/DFlash drafting
	case config.EngineStrata:
		if rec.Memory.UsesRAMOffload {
			// Hot-expert VRAM pool + RAM offload: very fast when hot pool covers most experts (24 GB+),
			// noticeably slower on tight 8-16 GB VRAM where cold experts stream over PCIe.
			hotRatio := float64(rec.Memory.GPUWeightsMiB) / math.Max(float64(rec.Memory.GPUWeightsMiB+rec.Memory.EstRAMMiB), 1.0)
			if hotRatio >= 0.55 {
				base *= 1.65
			} else {
				base *= 0.65
			}
		} else {
			base *= 1.9
		}
	default: // llama.cpp
		if rec.Memory.UsesRAMOffload {
			base *= 0.80
		}
	}
	return base
}

func evaluateCandidate(m CatalogModel, q QuantOption, caps SystemCapabilities, opts SolveOptions, minCtx int, maxCtxCap int) (Recommendation, bool) {
	usableVRAM := caps.Headroom.UsableVRAMMiB
	usableRAM := caps.Headroom.UsableRAMMiB

	if caps.UnifiedMemory {
		// On unified memory systems (Apple Silicon, DGX Spark, Strix Halo), VRAM and RAM share one pool.
		totalPool := caps.Headroom.UsableVRAMMiB
		if totalPool <= 0 {
			totalPool = caps.Headroom.UsableRAMMiB
		}
		usableVRAM = totalPool
		usableRAM = totalPool
	}

	// Non-GPU CPU fallback: allow small dense llama.cpp models to size against usable RAM.
	if caps.TargetGPU == nil || caps.TargetGPU.TotalVRAMMiB < 6*1024 {
		if m.Engine != config.EngineLlamaCpp || q.GPUWeightsMiB > usableRAM-2048 {
			return Recommendation{}, false
		}
		usableVRAM = usableRAM
	}

	// Gate unified-only frontier picks (e.g. DeepSeek-V4.1-Flash 97 GB) so they don't show up on 16–32 GB discrete PCs.
	if m.UnifiedPreferred && (!caps.UnifiedMemory || caps.UnifiedPoolMiB < 96*1024) {
		return Recommendation{}, false
	}

	// Enforce RAM floor and speed-viability gate for MoE / PLE / RAM-offloaded models.
	if !caps.UnifiedMemory && q.RAMWeightsMiB > 0 {
		ramReq := q.RAMWeightsMiB
		if q.MinUsableRAMMiB > ramReq {
			ramReq = q.MinUsableRAMMiB
		}
		if usableRAM < ramReq {
			return Recommendation{}, false
		}
		// Allow high-RAM tiered MoE models (e.g. 120B Qwen3.8-Flash-Next on Strata) whenever combined usable
		// VRAM + RAM cleanly holds the full model without SSD swapping and GPU VRAM >= 16 GB keeps hot experts warm.
		// Strictly gate out on 32 GB RAM rigs (e.g. 32/32) where 63-71 GiB weights would page to SSD.
		if q.RAMWeightsMiB >= 28*1024 {
			diskMiB := int(q.TotalSizeBytes / (1024 * 1024))
			if usableVRAM+usableRAM < diskMiB+2048 {
				return Recommendation{}, false
			}
			if caps.TargetGPU == nil || caps.TargetGPU.TotalVRAMMiB < 14*1024 {
				return Recommendation{}, false
			}
		}
	}

	mmprojMiB := 0
	var activeMMProj *MMProjSpec
	if opts.IncludeVision && m.MMProj != nil {
		mmprojMiB = m.MMProj.VRAMMiB
		cp := *m.MMProj
		activeMMProj = &cp
	}

	// Candidate context ladder from massive (256K) down to floor (32K).
	ctxLadder := []int{262144, 131072, 98304, 65536, 32768}
	kvOptions := []string{m.PreferredKVDtype}
	if m.FallbackKVDtype != "" && m.FallbackKVDtype != m.PreferredKVDtype {
		kvOptions = append(kvOptions, m.FallbackKVDtype)
	}

	chosenCtx := 0
	chosenKV := m.PreferredKVDtype
	var chosenMem MemoryBreakdown

	for _, kvDtype := range kvOptions {
		for _, ctxTokens := range ctxLadder {
			if ctxTokens < minCtx {
				continue
			}
			if maxCtxCap > 0 && ctxTokens > maxCtxCap {
				continue
			}
			if q.MaxContextTokens > 0 && ctxTokens > q.MaxContextTokens {
				continue
			}
			// Keep default context sensible per VRAM tier (avoid allocating unnecessary 256K on small cards).
			if !caps.UnifiedMemory && caps.TargetGPU != nil {
				vramGB := caps.TargetGPU.TotalVRAMMiB / 1024
				if vramGB <= 9 && ctxTokens > 65536 {
					continue
				}
				if vramGB <= 17 && ctxTokens > 131072 {
					continue
				}
			}

			kvMiB := estimateKVMiB(m, ctxTokens, kvDtype, DefaultBaselineParallel)
			weightsVRAM := q.GPUWeightsMiB
			if caps.UnifiedMemory {
				// On unified-memory hosts (Apple Silicon, DGX Spark, Strix Halo), the full weight footprint
				// lives in one shared pool — never under-count a large multi-shard model below its disk size.
				diskMiB := int(q.TotalSizeBytes / (1024 * 1024))
				if diskMiB > weightsVRAM {
					weightsVRAM = diskMiB
				}
			}
			totalVRAM := weightsVRAM + kvMiB + mmprojMiB + m.RuntimeOverheadMiB
			if totalVRAM <= usableVRAM {
				chosenCtx = ctxTokens
				chosenKV = kvDtype
				ramTotal := q.RAMWeightsMiB
				if caps.UnifiedMemory {
					ramTotal = totalVRAM
				}
				headroom := usableVRAM - totalVRAM
				// Dense models with CPU-resident token embedding do O(1) lookups (not expert streaming);
				// only MoE models spilling >=6 GiB of experts/PLE count as RAM offload.
				usesOffload := m.Architecture == "moe" && m.SupportsRAMOffload && q.RAMWeightsMiB >= 6144 && !caps.UnifiedMemory
				chosenMem = MemoryBreakdown{
					GPUWeightsMiB:      weightsVRAM,
					KVCacheMiB:         kvMiB,
					MMProjMiB:          mmprojMiB,
					RuntimeOverheadMiB: m.RuntimeOverheadMiB,
					TotalEstVRAMMiB:    totalVRAM,
					UsableVRAMMiB:      usableVRAM,
					VRAMHeadroomMiB:    headroom,
					EstRAMMiB:          ramTotal,
					UsableRAMMiB:       usableRAM,
					FitsInVRAM:         !usesOffload,
					UsesRAMOffload:     usesOffload,
					Summary: fmt.Sprintf("Est. %.1f / %.1f GiB usable VRAM (%dK ctx, %s KV, %.1f GiB headroom)",
						float64(totalVRAM)/1024.0, float64(usableVRAM)/1024.0, ctxTokens/1024, kvDtype, float64(headroom)/1024.0),
				}
				break
			}
		}
		if chosenCtx > 0 {
			break
		}
	}

	if chosenCtx == 0 {
		return Recommendation{}, false
	}

	variant := VariantBaseline64K
	variantLabel := fmt.Sprintf("%dK Agentic Baseline", chosenCtx/1024)
	variantIntent := "Balanced single-slot (parallel: 1) config sized for pi/opencode task chains with Windows desktop headroom reserved."
	if chosenCtx < BaselineMinContext {
		variant = VariantFloor32K
		variantLabel = "32K Floor (Tight VRAM)"
		variantIntent = "8 GB floor balance: maximizes usable model intelligence while holding a 32K minimum context window."
	} else if chosenCtx >= 131072 {
		variantLabel = fmt.Sprintf("%dK Extended Context", chosenCtx/1024)
		variantIntent = "High-VRAM headroom allows Q4-sweet-spot weights alongside an expansive 128K–256K context window (parallel: 1)."
	}

	localModelPath, localMMProjPath := findLocalWeights(opts.ModelsDir, opts.ExtraModelsDirs, q, activeMMProj)

	cfgID := config.SlugifyID(fmt.Sprintf("%s-%s-%s-%dk", m.Engine, m.Name, q.ID, chosenCtx/1024))
	cfgName := fmt.Sprintf("%s (%s · %dK)", m.Name, q.ID, chosenCtx/1024)

	rationale := fmt.Sprintf(
		"Selected %s (%s) for %s (%s): fits %.1f GiB inside %.1f GiB usable VRAM (after %.1f GiB OS/desktop reserve) with %dK context (%s KV, parallel: 1).",
		m.Name, q.ID, caps.VRAMTierLabel, m.Engine,
		float64(chosenMem.TotalEstVRAMMiB)/1024.0, float64(chosenMem.UsableVRAMMiB)/1024.0,
		float64(caps.Headroom.VRAMReserveMiB)/1024.0, chosenCtx/1024, chosenKV,
	)
	if chosenMem.UsesRAMOffload {
		rationale += fmt.Sprintf(" Streams ~%.1f GiB overflow/PLE data in host RAM (%.1f GiB usable).", float64(chosenMem.EstRAMMiB)/1024.0, float64(chosenMem.UsableRAMMiB)/1024.0)
	}

	vb := findBestVerifiedBenchmark(q.VerifiedBenchmarks, caps.VRAMTier, chosenCtx)
	estimatedNote := ""
	if vb == nil && (q.RAMWeightsMiB >= 28*1024 || m.UnifiedPreferred) {
		estimatedNote = "Hypothetical high-RAM Strata recommendation based on community sentiment (~30–60+ t/s on 24/64+ rigs) — not yet empirically benchmarked on a 64 GB+ host."
	}

	rec := Recommendation{
		Slot:                m.Slot,
		SlotTitle:           m.SlotTitle,
		Variant:             variant,
		VariantLabel:        variantLabel,
		VariantIntent:       variantIntent,
		Engine:              m.Engine,
		ModelID:             m.ID,
		ModelName:           m.Name,
		Family:              m.Family,
		Architecture:        m.Architecture,
		IntelligenceTier:    m.IntelligenceTier,
		Summary:             m.Summary,
		Quant:               q,
		ContextSize:         chosenCtx,
		KVDtype:             chosenKV,
		Parallel:            DefaultBaselineParallel,
		IncludeVision:       opts.IncludeVision && activeMMProj != nil,
		MMProj:              activeMMProj,
		Memory:              chosenMem,
		LocalModelPath:      localModelPath,
		LocalMMProjPath:     localMMProjPath,
		AlreadyDownloaded:   localModelPath != "",
		SuggestedConfigID:   cfgID,
		SuggestedConfigName: cfgName,
		FitRationale:        rationale,
		EstimatedNote:       estimatedNote,
		VerifiedBenchmark:   vb,
	}
	return rec, true
}

func engineSpeedBonus(m CatalogModel, caps SystemCapabilities) float64 {
	isBlackwell := caps.TargetGPU != nil && caps.TargetGPU.Blackwell
	switch m.Engine {
	case config.EngineBasalt:
		if isBlackwell {
			return 280.0
		}
		return -500.0
	case config.EngineStrata:
		if m.Architecture == "moe" && (caps.UnifiedMemory || caps.RAMTotalMiB >= 28*1024) {
			return 170.0
		}
		return 0.0
	default:
		return 0.0
	}
}

func quantHardwareAdjustment(m CatalogModel, q QuantOption, caps SystemCapabilities) float64 {
	isBlackwell := caps.TargetGPU != nil && caps.TargetGPU.Blackwell
	// NVFP4 GGUF lacks hardware FP4 tensor cores on non-Blackwell GPUs; prefer UD-Q4_K_XL on Ampere/Ada/AMD/Apple.
	if m.Engine == config.EngineLlamaCpp && strings.EqualFold(q.ID, "NVFP4") && !isBlackwell {
		return -60.0
	}
	return 0.0
}

func rankForIntelligence(m CatalogModel, q QuantOption, rec Recommendation, caps SystemCapabilities) float64 {
	// Primary axis: maximize model intelligence tier that cleanly fits with decent token speed!
	score := float64(m.IntelligenceTier) * 1000.0
	score += engineSpeedBonus(m, caps) + quantHardwareAdjustment(m, q, caps)

	// Strongly prefer Q4-class sweet-spot quants (min accuracy loss, best real-world time-to-task-completion).
	if q.Q4SweetSpot {
		score += 180.0
	}
	score += float64(q.QualityRank) * 4.0

	// Bonus for hitting 64K+ baseline cleanly with preferred (higher-precision) KV cache.
	if rec.ContextSize >= BaselineMinContext {
		score += 220.0
	}
	if rec.ContextSize >= HighContextTarget {
		score += 60.0
	}
	if rec.KVDtype == m.PreferredKVDtype {
		score += 60.0
	}

	// Dense models win ties over MoE in Slot 1 (Max Intelligence) ONLY when they fit 100% in VRAM cleanly
	// without heavy RAM offload, rewarding full active-parameter reasoning depth.
	if m.Architecture == "dense" && rec.Memory.FitsInVRAM {
		score += 220.0
	} else if rec.Memory.FitsInVRAM {
		score += 45.0
	}

	// On 128 GB+ unified rigs, strongly reward frontier specialist picks (e.g. DeepSeek-V4.1-Flash) in Slot 1.
	if caps.UnifiedMemory && caps.UnifiedPoolMiB >= 96*1024 && m.UnifiedPreferred {
		score += 400.0
	}
	return score
}

func rankForContext(m CatalogModel, q QuantOption, rec Recommendation, caps SystemCapabilities) float64 {
	// Primary goal: win the highest practical intelligence while delivering 128K–256K context (or 64K on 8 GB).
	score := float64(m.IntelligenceTier) * 850.0
	score += engineSpeedBonus(m, caps) + quantHardwareAdjustment(m, q, caps)

	if rec.ContextSize >= 262144 {
		score += 420.0
	} else if rec.ContextSize >= HighContextTarget {
		score += 300.0
	} else if rec.ContextSize >= BaselineMinContext {
		score += 180.0
	}
	if q.Q4SweetSpot {
		score += 140.0
	}
	score += float64(q.QualityRank) * 3.0
	if rec.KVDtype == m.PreferredKVDtype {
		score += 70.0
	}
	// Reward compact KV architectures (hybrid linear+GQA / sliding-window) that keep long-context prefill snappy.
	if m.KVMiBPer1KQ8 > 0 && m.KVMiBPer1KQ8 <= 15.0 {
		score += 90.0
	}
	// Reward Qwen4-35B-A3B MoE in long-context workflows where it fits cleanly.
	if strings.Contains(strings.ToLower(m.ID), "qwen4-35b") {
		score += 140.0
	}
	if rec.Memory.FitsInVRAM {
		score += 35.0
	}
	return score
}

func rankForSpeed(m CatalogModel, q QuantOption, rec Recommendation, caps SystemCapabilities) float64 {
	// Primary goal: sacrifice the LEAST intelligence while delivering vastly faster prefill & decode!
	activeB := m.ActiveParamsB
	if activeB <= 0 {
		activeB = 12.0
	}
	// Fast active-parameter throughput term (3B-4.5B active >> 12B-30B dense),
	// paired with strong intelligence retention so we prefer fast 3B-4.5B sweet spots (Qwen4 / Gemma 26B / E4B)
	// over tiny <=2.5B ultra-light sanity models (E2B) unless nothing larger fits.
	score := (900.0 / math.Max(activeB, 3.0)) * 2.0
	score += float64(m.IntelligenceTier) * 620.0
	if activeB <= 2.5 {
		score -= 350.0
	}
	score += engineSpeedBonus(m, caps) + quantHardwareAdjustment(m, q, caps)

	if rec.Memory.FitsInVRAM {
		score += 220.0
	} else if rec.Memory.UsesRAMOffload {
		score -= 180.0
	}
	if caps.TargetGPU != nil && caps.TargetGPU.Blackwell && caps.TargetGPU.TotalVRAMMiB >= 28*1024 &&
		rec.VerifiedBenchmark != nil && rec.VerifiedBenchmark.AvgGenTPS > 0 {
		score += math.Min(rec.VerifiedBenchmark.AvgGenTPS, 800.0) * 0.6
	}
	if q.Q4SweetSpot {
		score += 80.0
	}
	if rec.ContextSize >= BaselineMinContext {
		score += 100.0
	}
	return score
}

func estimateKVMiB(m CatalogModel, ctxTokens int, kvDtype string, parallel int) int {
	if parallel < 1 {
		parallel = 1
	}
	per1K := m.KVMiBPer1KQ8
	switch strings.ToLower(strings.TrimSpace(kvDtype)) {
	case "fp16", "f16", "bf16":
		if m.KVMiBPer1KFP16 > 0 {
			per1K = m.KVMiBPer1KFP16
		}
	case "q4_0", "q4":
		if m.KVMiBPer1KQ4 > 0 {
			per1K = m.KVMiBPer1KQ4
		}
	default: // q8_0, int8, fp8
		if m.KVMiBPer1KQ8 > 0 {
			per1K = m.KVMiBPer1KQ8
		}
	}
	totalTokens := float64(ctxTokens * parallel)
	return int(math.Ceil((totalTokens / 1024.0) * per1K))
}

func findLocalWeights(modelsDir string, extraModelsDirs []string, q QuantOption, mm *MMProjSpec) (modelPath, mmprojPath string) {
	dir := strings.TrimSpace(modelsDir)
	if dir == "" && len(extraModelsDirs) == 0 {
		return "", ""
	}
	app := config.DefaultAppConfig()
	app.Defaults.ModelsDir = dir
	app.Defaults.ExtraModelsDirs = extraModelsDirs

	candidates := append([]string{}, q.LocalFilenameHints...)
	if len(q.Files) > 0 {
		candidates = append(candidates, q.Files[0].Path, filepath.Base(q.Files[0].Path))
		repoFolder := strings.ReplaceAll(q.Repo, "/", "__")
		candidates = append(candidates, filepath.ToSlash(filepath.Join(repoFolder, q.Files[0].Path)))
	}
	for _, cand := range candidates {
		resolved := config.ResolveModelPath(app, cand)
		if info, err := os.Stat(resolved); err == nil && !info.IsDir() {
			modelPath = resolved
			break
		}
	}

	if mm != nil && mm.File != "" {
		for _, cand := range []string{mm.File, filepath.Base(mm.File)} {
			resolved := config.ResolveModelPath(app, cand)
			if info, err := os.Stat(resolved); err == nil && !info.IsDir() {
				mmprojPath = resolved
				break
			}
		}
	}
	return modelPath, mmprojPath
}

func findBestVerifiedBenchmark(list []VerifiedBenchmark, tier string, ctx int) *VerifiedBenchmark {
	if len(list) == 0 {
		return nil
	}
	attachTier := func(vb VerifiedBenchmark) *VerifiedBenchmark {
		if vb.SpeedTier == nil && vb.AvgGenTPS > 0 {
			vb.SpeedTier = bench.ClassifySpeedTier(vb.AvgGenTPS)
		}
		return &vb
	}
	for i := range list {
		if strings.EqualFold(list[i].TargetTier, tier) && list[i].ContextSize == ctx {
			return attachTier(list[i])
		}
	}
	for i := range list {
		if strings.EqualFold(list[i].TargetTier, tier) {
			return attachTier(list[i])
		}
	}
	return attachTier(list[0])
}

// RenderRecommendedYAML generates a ready-to-save, cleanly commented LlamaWatcher RunConfig YAML.
func RenderRecommendedYAML(rec Recommendation, caps SystemCapabilities, runtimeDir string, port int) string {
	if port <= 0 {
		port = 8080
	}

	var b strings.Builder
	fmt.Fprintf(&b, "# Auto-sized by LlamaWatcher for %s (%s)\n", caps.VRAMTierLabel, caps.Headroom.OSProfile)
	fmt.Fprintf(&b, "# %s\n", rec.FitRationale)
	fmt.Fprintf(&b, "# Defaults: parallel=1 baseline, %.1f GiB OS/desktop VRAM reserve. Use 'Copy AI Context' to optimize further.\n",
		float64(caps.Headroom.VRAMReserveMiB)/1024.0)

	if rec.Engine != config.EngineLlamaCpp {
		fmt.Fprintf(&b, "engine: %s\n", rec.Engine)
	}
	fmt.Fprintf(&b, "name: %s\n", yamlScalar(rec.SuggestedConfigName))
	fmt.Fprintf(&b, "description: %s\n", yamlScalar(fmt.Sprintf("%s — %s (%s)", rec.VariantLabel, rec.Memory.Summary, rec.VariantIntent)))

	if strings.TrimSpace(runtimeDir) != "" {
		fmt.Fprintf(&b, "runtime_dir: %s\n", yamlScalar(runtimeDir))
	}
	b.WriteString("priority: below_normal\n")
	b.WriteString("auto_restart: false\n")

	// Pin strictly to the largest available GPU when NVIDIA multi-GPU or discrete NVIDIA GPU is targeted.
	env := map[string]string{}
	if caps.TargetGPU != nil && caps.TargetGPU.Vendor == "nvidia" && !caps.UnifiedMemory {
		env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
		env["CUDA_VISIBLE_DEVICES"] = fmt.Sprintf("%d", caps.TargetGPU.Index)
	}
	if len(env) > 0 {
		b.WriteString("env:\n")
		keys := make([]string, 0, len(env))
		for k := range env {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&b, "  %s: %s\n", k, yamlScalar(env[k]))
		}
	}

	b.WriteString("host: 127.0.0.1\n")
	fmt.Fprintf(&b, "port: %d\n", port)

	modelVal := rec.LocalModelPath
	if modelVal == "" && len(rec.Quant.Files) > 0 {
		repoFolder := strings.ReplaceAll(rec.Quant.Repo, "/", "__")
		modelVal = filepath.ToSlash(filepath.Join(repoFolder, rec.Quant.Files[0].Path))
	}
	if rec.Engine != config.EngineStrata || modelVal != "" {
		if rec.Engine == config.EngineStrata && rec.LocalModelPath == "" && rec.Quant.StrataFamily != "" && rec.Quant.StrataModel != "" {
			// Strata can fetch & prepare native packs directly via args.family + args.model if not already on disk.
			fmt.Fprintf(&b, "# model: %s\n", yamlScalar(modelVal))
		} else {
			fmt.Fprintf(&b, "model: %s\n", yamlScalar(modelVal))
		}
	}
	if rec.IncludeVision && rec.MMProj != nil && rec.Engine == config.EngineLlamaCpp {
		mmVal := rec.LocalMMProjPath
		if mmVal == "" {
			repoFolder := strings.ReplaceAll(rec.MMProj.Repo, "/", "__")
			mmVal = filepath.ToSlash(filepath.Join(repoFolder, rec.MMProj.File))
		}
		fmt.Fprintf(&b, "mmproj: %s\n", yamlScalar(mmVal))
	}

	args := buildEngineArgs(rec, caps)
	b.WriteString("\nargs:\n")
	argKeys := make([]string, 0, len(args))
	for k := range args {
		argKeys = append(argKeys, k)
	}
	sort.Strings(argKeys)
	for _, k := range argKeys {
		writeYAMLArg(&b, k, args[k])
	}
	return b.String()
}

// RenderPairYAML generates a single managed LlamaWatcher Pair RunConfig YAML containing both
// the primary Planner and its co-resident Companion subagent behind LlamaWatcher's Pair Mux proxy.
func RenderPairYAML(pair, sub Recommendation, caps SystemCapabilities, plannerRuntimeDir, subagentRuntimeDir string, port int) string {
	if port <= 0 {
		port = 8082
	}

	var b strings.Builder
	fmt.Fprintf(&b, "# Auto-sized Dual-Model Pair by LlamaWatcher for %s (%s)\n", caps.VRAMTierLabel, caps.Headroom.OSProfile)
	fmt.Fprintf(&b, "# %s\n", pair.FitRationale)
	b.WriteString("# Single endpoint serves BOTH models via built-in Pair Mux (GET /v1/models lists 'planner' and 'subagent').\n")

	if pair.Engine != config.EngineLlamaCpp {
		fmt.Fprintf(&b, "engine: %s\n", pair.Engine)
	}
	b.WriteString("pair_alias: planner\n")
	fmt.Fprintf(&b, "name: %s\n", yamlScalar(pair.SuggestedConfigName))
	fmt.Fprintf(&b, "description: %s\n", yamlScalar(fmt.Sprintf("%s — %s", pair.VariantLabel, pair.Memory.Summary)))

	if strings.TrimSpace(plannerRuntimeDir) != "" {
		fmt.Fprintf(&b, "runtime_dir: %s\n", yamlScalar(plannerRuntimeDir))
	}
	b.WriteString("priority: below_normal\n")
	b.WriteString("auto_restart: false\n")

	env := map[string]string{}
	if caps.TargetGPU != nil && caps.TargetGPU.Vendor == "nvidia" && !caps.UnifiedMemory {
		env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
		env["CUDA_VISIBLE_DEVICES"] = fmt.Sprintf("%d", caps.TargetGPU.Index)
	}
	if len(env) > 0 {
		b.WriteString("env:\n")
		keys := make([]string, 0, len(env))
		for k := range env {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&b, "  %s: %s\n", k, yamlScalar(env[k]))
		}
	}

	b.WriteString("host: 127.0.0.1\n")
	fmt.Fprintf(&b, "port: %d\n", port)

	writeModelField := func(indent string, r Recommendation) {
		modelVal := r.LocalModelPath
		if modelVal == "" && len(r.Quant.Files) > 0 {
			repoFolder := strings.ReplaceAll(r.Quant.Repo, "/", "__")
			modelVal = filepath.ToSlash(filepath.Join(repoFolder, r.Quant.Files[0].Path))
		}
		if r.Engine == config.EngineStrata && r.LocalModelPath == "" && r.Quant.StrataFamily != "" && r.Quant.StrataModel != "" {
			fmt.Fprintf(&b, "%s# model: %s\n", indent, yamlScalar(modelVal))
			fmt.Fprintf(&b, "%smodel: %s\n", indent, yamlScalar(r.Quant.StrataFamily))
		} else if modelVal != "" {
			fmt.Fprintf(&b, "%smodel: %s\n", indent, yamlScalar(modelVal))
		}
	}

	writeModelField("", pair)

	pArgs := buildEngineArgs(pair, caps)
	b.WriteString("\nargs:\n")
	pKeys := make([]string, 0, len(pArgs))
	for k := range pArgs {
		pKeys = append(pKeys, k)
	}
	sort.Strings(pKeys)
	for _, k := range pKeys {
		writeYAMLArg(&b, k, pArgs[k])
	}

	b.WriteString("\ncompanion:\n")
	fmt.Fprintf(&b, "  name: %s\n", yamlScalar(fmt.Sprintf("%s (%s · 32K Subagent)", shortModelLabel(sub.ModelName), sub.Quant.ID)))
	b.WriteString("  alias: subagent\n")
	fmt.Fprintf(&b, "  engine: %s\n", sub.Engine)
	if strings.TrimSpace(subagentRuntimeDir) != "" {
		fmt.Fprintf(&b, "  runtime_dir: %s\n", yamlScalar(subagentRuntimeDir))
	}
	writeModelField("  ", sub)

	sArgs := buildEngineArgs(sub, caps)
	b.WriteString("  args:\n")
	sKeys := make([]string, 0, len(sArgs))
	for k := range sArgs {
		sKeys = append(sKeys, k)
	}
	sort.Strings(sKeys)
	for _, k := range sKeys {
		writeYAMLArgIndent(&b, "    ", k, sArgs[k])
	}
	return b.String()
}

func buildEngineArgs(rec Recommendation, caps SystemCapabilities) map[string]any {
	args := map[string]any{}

	// Load catalog harness args if present on the model.
	if cat, err := LoadEmbeddedCatalog(); err == nil {
		for _, m := range cat.Models {
			if m.ID == rec.ModelID {
				for k, v := range m.HarnessArgs {
					args[k] = v
				}
				break
			}
		}
	}

	switch rec.Engine {
	case config.EngineBasalt:
		args["gpu"] = 0 // Pinned via CUDA_VISIBLE_DEVICES to the largest GPU
		args["max-context"] = rec.ContextSize
		args["max-running"] = rec.Parallel
		args["kv"] = rec.KVDtype
		if rec.IncludeVision {
			args["vision"] = "dynamic"
		}
	case config.EngineStrata:
		args["context"] = fmt.Sprintf("%dk", rec.ContextSize/1024)
		args["parallel"] = rec.Parallel
		args["kv"] = rec.KVDtype
		args["tune"] = "skip"
		args["vram-reserve-mib"] = caps.Headroom.VRAMReserveMiB
		if caps.TargetGPU != nil && caps.TargetGPU.Vendor == "nvidia" && !caps.UnifiedMemory {
			args["gpu"] = 0 // Pinned via CUDA_VISIBLE_DEVICES to largest GPU
		}
		if rec.IncludeVision {
			args["vision"] = "on"
		} else {
			args["vision"] = "off"
		}
		if rec.LocalModelPath == "" && rec.Quant.StrataFamily != "" && rec.Quant.StrataModel != "" {
			args["family"] = rec.Quant.StrataFamily
			args["model"] = rec.Quant.StrataModel
		}
	default: // llama.cpp
		args["ctx-size"] = rec.ContextSize
		args["parallel"] = rec.Parallel
		args["jinja"] = true
		args["threads"] = caps.RecommendedThreads
		if caps.TargetGPU != nil && caps.TargetGPU.TotalVRAMMiB >= 6*1024 {
			args["n-gpu-layers"] = 999
			args["flash-attn"] = "on"
			args["cache-type-k"] = rec.KVDtype
			args["cache-type-v"] = rec.KVDtype
			if caps.TargetGPU.Vendor == "nvidia" && !caps.UnifiedMemory {
				args["device"] = "CUDA0"
				args["main-gpu"] = 0
			}
		} else {
			args["n-gpu-layers"] = 0
			args["flash-attn"] = "off"
		}
	}
	return args
}

func yamlScalar(v string) string {
	b, err := yaml.Marshal(v)
	if err != nil {
		return fmt.Sprintf("%q", v)
	}
	return strings.TrimSpace(string(b))
}

func writeYAMLArg(b *strings.Builder, key string, val any) {
	writeYAMLArgIndent(b, "  ", key, val)
}

func writeYAMLArgIndent(b *strings.Builder, indent, key string, val any) {
	switch typed := val.(type) {
	case []any:
		fmt.Fprintf(b, "%s%s:\n", indent, key)
		for _, item := range typed {
			fmt.Fprintf(b, "%s  - %s\n", indent, yamlScalar(fmt.Sprint(item)))
		}
	case []string:
		fmt.Fprintf(b, "%s%s:\n", indent, key)
		for _, item := range typed {
			fmt.Fprintf(b, "%s  - %s\n", indent, yamlScalar(item))
		}
	case bool:
		fmt.Fprintf(b, "%s%s: %v\n", indent, key, typed)
	case int:
		fmt.Fprintf(b, "%s%s: %d\n", indent, key, typed)
	case float64:
		if typed == math.Trunc(typed) {
			fmt.Fprintf(b, "%s%s: %d\n", indent, key, int(typed))
		} else {
			fmt.Fprintf(b, "%s%s: %g\n", indent, key, typed)
		}
	default:
		fmt.Fprintf(b, "%s%s: %s\n", indent, key, yamlScalar(fmt.Sprint(typed)))
	}
}
