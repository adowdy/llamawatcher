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
	VariantBaseline64K      = "baseline_64k"
	VariantHighIntel32K     = "high_intelligence_32k"
	VariantFloor32K         = "floor_32k"
	BaselineMinContext      = 65536
	FloorMinContext         = 32768
	DefaultBaselineParallel = 1
)

// SolveOptions customizes the hybrid fit solver for a user request.
type SolveOptions struct {
	Engine        string `json:"engine,omitempty"`         // llama.cpp | basalt | strata (empty -> caps.RecommendedEngine)
	IncludeVision bool   `json:"include_vision,omitempty"` // Include mmproj/vision sidecar in VRAM budget
	ModelsDir     string `json:"models_dir,omitempty"`     // Used to detect already-downloaded local weights
	RuntimeDir    string `json:"runtime_dir,omitempty"`    // Preferred installed runtime_dir for the target engine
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
	YAML                  string             `json:"yaml"`
	VerifiedBenchmark     *VerifiedBenchmark `json:"verified_benchmark,omitempty"`
	ShortContextAlternate *Recommendation    `json:"short_context_alternate,omitempty"`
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

	// Collect models for the winning engine grouped by canonical 3 slots.
	slotOrder := []string{"flagship", "fast", "specialist"}
	bySlot := map[string][]CatalogModel{}
	allEngineModels := make([]CatalogModel, 0)
	for _, m := range cat.Models {
		if m.Engine != selectedEngine {
			continue
		}
		bySlot[m.Slot] = append(bySlot[m.Slot], m)
		allEngineModels = append(allEngineModels, m)
	}

	// In unified auto mode (no explicit engine filter), prepare ordered fallback engine pools
	// solely to backfill any slot where the winning engine has no fitting pack (e.g. 16 GB Blackwell).
	var fallbackEngines []string
	if !explicitEngine {
		fallbackEngines = orderedFallbackEngines(caps, selectedEngine)
	}

	usedModelIDs := map[string]bool{}
	usedBaseModels := map[string]bool{}
	for _, slot := range slotOrder {
		pool := bySlot[slot]
		// Primary pass: fill from the hardware-winning engine first.
		primary, ok := pickBestForPool(pool, caps, opts, BaselineMinContext, usedModelIDs, usedBaseModels)
		if !ok {
			// Fall back to 32K floor (e.g., 8 GB VRAM floor where weights + 64K cannot coexist cleanly).
			primary, ok = pickBestForPool(pool, caps, opts, FloorMinContext, usedModelIDs, usedBaseModels)
		}
		if !ok {
			primary, ok = pickBestForPool(allEngineModels, caps, opts, BaselineMinContext, usedModelIDs, usedBaseModels)
		}
		if !ok {
			primary, ok = pickBestForPool(allEngineModels, caps, opts, FloorMinContext, usedModelIDs, usedBaseModels)
		}
		activeSlotPool := pool
		activeEnginePool := allEngineModels
		if !ok && len(fallbackEngines) > 0 {
			for _, fbEng := range fallbackEngines {
				fbSlotPool, fbAllPool := filterCatalogByEngineAndSlot(cat, fbEng, slot)
				primary, ok = pickBestForPool(fbSlotPool, caps, opts, BaselineMinContext, usedModelIDs, usedBaseModels)
				if !ok {
					primary, ok = pickBestForPool(fbSlotPool, caps, opts, FloorMinContext, usedModelIDs, usedBaseModels)
				}
				if !ok {
					primary, ok = pickBestForPool(fbAllPool, caps, opts, BaselineMinContext, usedModelIDs, usedBaseModels)
				}
				if !ok {
					primary, ok = pickBestForPool(fbAllPool, caps, opts, FloorMinContext, usedModelIDs, usedBaseModels)
				}
				if ok {
					activeSlotPool = fbSlotPool
					activeEnginePool = fbAllPool
					break
				}
			}
		}
		if !ok {
			continue
		}

		// Ensure slot label reflects the canonical slot role even when filled from another model entry.
		primary.Slot = slot
		usedModelIDs[primary.ModelID] = true
		usedBaseModels[baseModelKey(primary.ModelID)] = true

		// Check whether shrinking context from 64K -> 32K unlocks a meaningfully smarter model or higher quant!
		if primary.ContextSize >= BaselineMinContext {
			if alt, hasAlt := pickStronger32KAlternate(activeSlotPool, activeEnginePool, primary, caps, opts); hasAlt {
				alt.Slot = slot
				alt.Variant = VariantHighIntel32K
				alt.VariantLabel = "32K High-Intelligence / One-Shot"
				alt.VariantIntent = fmt.Sprintf("Shrinks context from %dK -> 32K to unlock %s (%s) for higher-accuracy 1-shot or short-chain tasks.",
					primary.ContextSize/1024, alt.ModelName, alt.Quant.ID)
				alt.SuggestedConfigID = config.SlugifyID(fmt.Sprintf("%s-%s-%s-32k", alt.Engine, alt.ModelName, alt.Quant.ID))
				alt.SuggestedConfigName = fmt.Sprintf("%s (%s · 32K High-Intel)", alt.ModelName, alt.Quant.ID)
				alt.YAML = RenderRecommendedYAML(alt, caps, opts.RuntimeDir, port)
				primary.ShortContextAlternate = &alt
			}
		}

		primary.YAML = RenderRecommendedYAML(primary, caps, opts.RuntimeDir, port)
		resp.Recommendations = append(resp.Recommendations, primary)
	}

	return resp
}

func orderedFallbackEngines(caps SystemCapabilities, primaryEngine string) []string {
	eligibleSet := map[string]bool{}
	for _, e := range caps.EligibleEngines {
		eligibleSet[config.NormalizeEngine(e)] = true
	}
	if len(eligibleSet) == 0 {
		eligibleSet[config.EngineLlamaCpp] = true
	}
	// Prefer Strata next when RAM is abundant (>=48 GiB), otherwise llama.cpp first for universal GGUF coverage.
	order := []string{config.EngineLlamaCpp, config.EngineStrata, config.EngineBasalt}
	if caps.RAMTotalMiB >= 48*1024 {
		order = []string{config.EngineStrata, config.EngineLlamaCpp, config.EngineBasalt}
	}
	var out []string
	for _, e := range order {
		if e == primaryEngine || !eligibleSet[e] {
			continue
		}
		if e == config.EngineBasalt && (caps.TargetGPU == nil || !caps.TargetGPU.Blackwell) {
			continue
		}
		out = append(out, e)
	}
	return out
}

func filterCatalogByEngineAndSlot(cat *Catalog, engine, slot string) (slotPool, allPool []CatalogModel) {
	for _, m := range cat.Models {
		if m.Engine != engine {
			continue
		}
		allPool = append(allPool, m)
		if m.Slot == slot {
			slotPool = append(slotPool, m)
		}
	}
	return slotPool, allPool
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

func pickBestForPool(pool []CatalogModel, caps SystemCapabilities, opts SolveOptions, minCtx int, excludeModels map[string]bool, excludeBaseModels map[string]bool) (Recommendation, bool) {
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
			sc := rankCandidate(m, q, cand, caps)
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

func pickStronger32KAlternate(slotPool, enginePool []CatalogModel, baseline Recommendation, caps SystemCapabilities, opts SolveOptions) (Recommendation, bool) {
	candidates := append([]CatalogModel{}, slotPool...)
	for _, m := range enginePool {
		if m.Slot != baseline.Slot {
			candidates = append(candidates, m)
		}
	}

	var best *scoredCandidate
	for _, m := range candidates {
		for _, q := range m.Quants {
			// Must be genuinely higher intelligence tier OR same model with higher quant quality rank.
			isSmarterModel := m.IntelligenceTier > baseline.IntelligenceTier
			isHigherQuant := m.ID == baseline.ModelID && q.QualityRank >= baseline.Quant.QualityRank+5
			if !isSmarterModel && !isHigherQuant {
				continue
			}
			// Only advertise as a 32K alternate if it did NOT already fit at 64K (otherwise 64K baseline would have chosen it!).
			if _, fits64 := evaluateCandidate(m, q, caps, opts, BaselineMinContext, 0); fits64 {
				continue
			}
			cand, ok := evaluateCandidate(m, q, caps, opts, FloorMinContext, FloorMinContext)
			if !ok {
				continue
			}
			sc := float64(m.IntelligenceTier)*1000.0 + float64(q.QualityRank)*10.0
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

	// Enforce RAM floor for MoE / PLE / RAM-offloaded models.
	if !caps.UnifiedMemory && q.RAMWeightsMiB > 0 {
		ramReq := q.RAMWeightsMiB
		if q.MinUsableRAMMiB > ramReq {
			ramReq = q.MinUsableRAMMiB
		}
		if usableRAM < ramReq {
			return Recommendation{}, false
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
			totalVRAM := q.GPUWeightsMiB + kvMiB + mmprojMiB + m.RuntimeOverheadMiB
			if totalVRAM <= usableVRAM {
				chosenCtx = ctxTokens
				chosenKV = kvDtype
				ramTotal := q.RAMWeightsMiB
				if caps.UnifiedMemory {
					ramTotal = totalVRAM
				}
				headroom := usableVRAM - totalVRAM
				usesOffload := m.SupportsRAMOffload && q.RAMWeightsMiB >= 6144 && !caps.UnifiedMemory
				chosenMem = MemoryBreakdown{
					GPUWeightsMiB:      q.GPUWeightsMiB,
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

	localModelPath, localMMProjPath := findLocalWeights(opts.ModelsDir, q, activeMMProj)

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
		VerifiedBenchmark:   findBestVerifiedBenchmark(q.VerifiedBenchmarks, caps.VRAMTier, chosenCtx),
	}
	return rec, true
}

func rankCandidate(m CatalogModel, q QuantOption, rec Recommendation, caps SystemCapabilities) float64 {
	// Primary axis: maximize model intelligence tier that cleanly fits!
	score := float64(m.IntelligenceTier) * 1000.0

	// Strongly prefer Q4-class sweet-spot quants (min accuracy loss, best real-world time-to-task-completion).
	if q.Q4SweetSpot {
		score += 180.0
	}
	score += float64(q.QualityRank) * 4.0

	// Bonus for hitting 64K+ baseline cleanly with preferred (higher-precision) KV cache.
	if rec.ContextSize >= BaselineMinContext {
		score += 220.0
	}
	if rec.ContextSize >= 131072 {
		score += 80.0
	}
	if rec.KVDtype == m.PreferredKVDtype {
		score += 60.0
	}

	// Bonus for Qwen4-35B-A3B flagship priority when it genuinely fits.
	if strings.Contains(strings.ToLower(m.ID), "qwen4-35b") {
		score += 120.0
	}

	// On 128 GB+ unified rigs, strongly reward frontier specialist picks (e.g. DeepSeek-V4.1-Flash) in the specialist slot.
	if caps.UnifiedMemory && caps.UnifiedPoolMiB >= 96*1024 && m.UnifiedPreferred {
		score += 400.0
	}

	// Prefer full-VRAM residency over heavy RAM offload when intelligence tier is equal.
	if rec.Memory.FitsInVRAM {
		score += 45.0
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

func findLocalWeights(modelsDir string, q QuantOption, mm *MMProjSpec) (modelPath, mmprojPath string) {
	dir := strings.TrimSpace(modelsDir)
	if dir == "" {
		return "", ""
	}
	app := config.DefaultAppConfig()
	app.Defaults.ModelsDir = dir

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
	switch typed := val.(type) {
	case []any:
		fmt.Fprintf(b, "  %s:\n", key)
		for _, item := range typed {
			fmt.Fprintf(b, "    - %s\n", yamlScalar(fmt.Sprint(item)))
		}
	case []string:
		fmt.Fprintf(b, "  %s:\n", key)
		for _, item := range typed {
			fmt.Fprintf(b, "    - %s\n", yamlScalar(item))
		}
	case bool:
		fmt.Fprintf(b, "  %s: %v\n", key, typed)
	case int:
		fmt.Fprintf(b, "  %s: %d\n", key, typed)
	case float64:
		if typed == math.Trunc(typed) {
			fmt.Fprintf(b, "  %s: %d\n", key, int(typed))
		} else {
			fmt.Fprintf(b, "  %s: %g\n", key, typed)
		}
	default:
		fmt.Fprintf(b, "  %s: %s\n", key, yamlScalar(fmt.Sprint(typed)))
	}
}
