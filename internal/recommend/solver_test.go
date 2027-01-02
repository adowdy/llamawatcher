package recommend

import (
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

func TestEmbeddedCatalogValidAndEveryPresetSolvesCleanly(t *testing.T) {
	cat, err := LoadEmbeddedCatalog()
	if err != nil {
		t.Fatalf("LoadEmbeddedCatalog: %v", err)
	}

	presets := ListHardwarePresets()
	engines := []string{config.EngineLlamaCpp, config.EngineBasalt, config.EngineStrata}

	for _, preset := range presets {
		caps := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: preset.ID})
		for _, eng := range engines {
			res := Solve(cat, caps, SolveOptions{Engine: eng})
			// Basalt on 8-12 GB cards has no <14 GB official .basalt pack, which is expected.
			if eng == config.EngineBasalt && preset.VRAMGiB < 16 {
				continue
			}
			if len(res.Recommendations) == 0 {
				t.Fatalf("preset=%s engine=%s returned 0 recommendations", preset.ID, eng)
			}
			for _, rec := range res.Recommendations {
				wantPar := 1
				if rec.Slot == SlotAllRounder || rec.Slot == SlotSharedPair {
					wantPar = 2
				}
				if rec.Parallel != wantPar {
					t.Fatalf("preset=%s engine=%s slot=%s model=%s parallel=%d, want %d", preset.ID, eng, rec.Slot, rec.ModelID, rec.Parallel, wantPar)
				}
				if rec.Memory.TotalEstVRAMMiB > rec.Memory.UsableVRAMMiB {
					t.Fatalf("preset=%s engine=%s model=%s over budget: est=%d > usable=%d",
						preset.ID, eng, rec.ModelID, rec.Memory.TotalEstVRAMMiB, rec.Memory.UsableVRAMMiB)
				}
				rc, perr := config.ParseRunConfigYAML(rec.YAML, rec.SuggestedConfigID)
				if perr != nil {
					t.Fatalf("preset=%s engine=%s model=%s invalid YAML: %v\n%s", preset.ID, eng, rec.ModelID, perr, rec.YAML)
				}
				if config.NormalizeEngine(rc.Engine) != eng {
					t.Fatalf("preset=%s engine=%s parsed YAML engine=%q", preset.ID, eng, rc.Engine)
				}
				if rec.ShortContextAlternate != nil {
					alt := rec.ShortContextAlternate
					if alt.ContextSize != FloorMinContext {
						t.Fatalf("expected 32K short-context alternate, got %d", alt.ContextSize)
					}
					if _, aerr := config.ParseRunConfigYAML(alt.YAML, alt.SuggestedConfigID); aerr != nil {
						t.Fatalf("invalid alternate YAML: %v\n%s", aerr, alt.YAML)
					}
				}
			}
		}
	}
}

func TestFlagshipPicksAndShortContextAlternateBehavior(t *testing.T) {
	cat, err := LoadEmbeddedCatalog()
	if err != nil {
		t.Fatal(err)
	}

	// Print the solved matrix for every preset so CI/reviewers can verify every tier's exact picks.
	for _, p := range ListHardwarePresets() {
		caps := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: p.ID})
		res := Solve(cat, caps, SolveOptions{})
		t.Logf("=== PRESET %s (usable VRAM=%.1f GiB, RAM=%.1f GiB) ===", p.ID, float64(caps.Headroom.UsableVRAMMiB)/1024.0, float64(caps.Headroom.UsableRAMMiB)/1024.0)
		for _, r := range res.Recommendations {
			altStr := ""
			if r.ShortContextAlternate != nil {
				altStr = " | 32K-Alt: " + r.ShortContextAlternate.ModelName + " (" + r.ShortContextAlternate.Quant.ID + ")"
			}
			if r.PairCompanion != nil {
				altStr = " + Subagent: " + r.PairCompanion.Engine + " | " + r.PairCompanion.ModelName + " (" + r.PairCompanion.Quant.ID + ", 32K)"
			}
			p2Str := ""
			if r.Parallel2Possible {
				p2Str = " | [P2 fits]"
			}
			t.Logf("  [%s] %s | %s (%s) | %dK ctx | VRAM %.1f GiB | RAM %.1f GiB%s%s",
				r.SlotTitle, r.Engine, r.ModelName, r.Quant.ID, r.ContextSize/1024,
				float64(r.Memory.TotalEstVRAMMiB)/1024.0, float64(r.Memory.EstRAMMiB)/1024.0, altStr, p2Str)
		}
	}

	// 1. RTX 5090 (32 GB / 32 GB) settles on Basalt for Slots 1, 2, 4 + Slot 5 Concurrent 2 (no Dual-Model Pair slot).
	caps5090 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-32gb-5090"})
	res5090 := Solve(cat, caps5090, SolveOptions{})
	if res5090.SelectedEngine != config.EngineBasalt {
		t.Fatalf("5090 SelectedEngine = %q, want basalt", res5090.SelectedEngine)
	}
	if len(res5090.Recommendations) < 4 {
		t.Fatalf("5090 expected >=4 slots (Slots 1, 2, 4 + Slot 5 Concurrent 2), got %d", len(res5090.Recommendations))
	}
	var allRounder5090, slot1_5090, slot2_5090, sub5090, shared5090 *Recommendation
	for i := range res5090.Recommendations {
		r := &res5090.Recommendations[i]
		if r.Slot == SlotPair {
			t.Fatalf("5090 must NOT emit removed SlotPair Dual-Model Pair recommendation, got %+v", r)
		}
		if r.Engine != config.EngineBasalt {
			t.Fatalf("5090 expected Basalt across all slots, got %q for %s (%s)", r.Engine, r.ModelID, r.Slot)
		}
		if strings.Contains(r.ModelID, "flash-next") {
			t.Fatalf("32/32 RTX 5090 must not recommend RAM-thrashing 120B flash-next")
		}
		switch r.Slot {
		case SlotAllRounder:
			allRounder5090 = r
		case SlotIntelligence:
			slot1_5090 = r
		case SlotContext:
			slot2_5090 = r
		case SlotSubagent:
			sub5090 = r
		case SlotSharedPair:
			shared5090 = r
		}
	}
	if res5090.Recommendations[0].Slot != SlotAllRounder || allRounder5090 == nil {
		t.Fatalf("5090 expected Slot 0 All-Rounder first, got slot=%q", res5090.Recommendations[0].Slot)
	}
	if allRounder5090.ModelID != "basalt-qwen4-35b-a3b" || allRounder5090.Parallel != 2 || allRounder5090.ContextSize != 262144 || !allRounder5090.IncludeVision || allRounder5090.Memory.MMProjMiB <= 0 {
		t.Fatalf("5090 Slot 0 All-Rounder unexpected: %+v", allRounder5090)
	}
	arRC, arErr := config.ParseRunConfigYAML(allRounder5090.YAML, allRounder5090.SuggestedConfigID)
	if arErr != nil || arRC.Args["max-running"] != 2 || arRC.Args["kv-pool"] != 262144 || arRC.Args["prompt-cache"] != 2 || arRC.Args["vision"] != "dynamic" {
		t.Fatalf("5090 Slot 0 All-Rounder YAML invalid or missing flags: err=%v args=%+v\n%s", arErr, arRC.Args, allRounder5090.YAML)
	}
	if slot1_5090 == nil || slot2_5090 == nil || slot1_5090.ModelID != "basalt-muse-glimmer-1.5-30b" || slot2_5090.ModelID != "basalt-qwen4-35b-a3b" {
		t.Fatalf("5090 slots 1/2 = [%v, %v], want [basalt-muse-glimmer-1.5-30b, basalt-qwen4-35b-a3b]", slot1_5090, slot2_5090)
	}
	if sub5090 == nil || sub5090.ContextSize != FloorMinContext || sub5090.ModelID != "basalt-qwen4-35b-a3b" {
		t.Fatalf("5090 Slot 4 expected full-GPU Basalt Qwen4-35B 32K subagent, got %+v", sub5090)
	}
	if shared5090 == nil || shared5090.ModelID != "basalt-muse-glimmer-1.5-30b" || shared5090.Parallel != 2 || shared5090.PerSlotContext < 131072 {
		t.Fatalf("5090 Slot 5 expected Concurrent 2 Basalt Glimmer >=2x128K P2, got %+v", shared5090)
	}
	if !strings.Contains(shared5090.SlotTitle, "Concurrent 2") {
		t.Fatalf("5090 Slot 5 expected Concurrent 2 title, got %q", shared5090.SlotTitle)
	}
	sharedRC, serr := config.ParseRunConfigYAML(shared5090.YAML, shared5090.SuggestedConfigID)
	if serr != nil || sharedRC.IsSharedPair() || sharedRC.SubagentProfile != nil || sharedRC.PairAlias != "" {
		t.Fatalf("5090 Slot 5 Concurrent 2 YAML must omit pair_alias/subagent_profile: err=%v rc=%+v\n%s", serr, sharedRC, shared5090.YAML)
	}
	if sharedRC.Args["max-running"] != 2 {
		t.Fatalf("5090 Slot 5 Concurrent 2 expected max-running=2, got %#v\n%s", sharedRC.Args["max-running"], shared5090.YAML)
	}
	if !sub5090.Parallel2Possible || sub5090.Parallel != 1 || sub5090.Parallel2Note == "" {
		t.Fatalf("5090 Slot 4 expected Parallel2Possible=true with Parallel=1 baseline, got possible=%v parallel=%d note=%q",
			sub5090.Parallel2Possible, sub5090.Parallel, sub5090.Parallel2Note)
	}
	if !strings.Contains(sub5090.Parallel2Note, "Concurrent 2 ready") || strings.Contains(sub5090.Parallel2Note, "Parallel 2 fits") {
		t.Fatalf("5090 Slot 4 expected 'Concurrent 2 ready' wording, got %q", sub5090.Parallel2Note)
	}

	// 2. 24 GB VRAM + 64 GB RAM (Headless Linux): hypothetical Strata Qwen3.8-Flash-Next IQ3_XXS wins Slot 1 (Tier 5)
	//    with explicit EstimatedNote and full-GPU Strata Qwen4 Subagent (Slot 4), without Dual-Model Pair slot.
	caps24x64 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "linux-24gb-headless"})
	res24x64 := Solve(cat, caps24x64, SolveOptions{})
	if len(res24x64.Recommendations) < 3 {
		t.Fatalf("24GB+64RAM expected >=3 slots, got %d", len(res24x64.Recommendations))
	}
	var slot1_24x64, sub24x64 *Recommendation
	for i := range res24x64.Recommendations {
		if res24x64.Recommendations[i].Slot == SlotPair {
			t.Fatalf("24/64 must NOT emit removed SlotPair recommendation, got %+v", res24x64.Recommendations[i])
		}
		if res24x64.Recommendations[i].Slot == SlotIntelligence {
			slot1_24x64 = &res24x64.Recommendations[i]
		}
		if res24x64.Recommendations[i].Slot == SlotSubagent {
			sub24x64 = &res24x64.Recommendations[i]
		}
	}
	if slot1_24x64 == nil || slot1_24x64.ModelID != "strata-qwen38-flash-next" || slot1_24x64.EstimatedNote == "" {
		t.Fatalf("24/64 Slot 1 expected hypothetical strata-qwen38-flash-next with EstimatedNote, got %+v", slot1_24x64)
	}
	if sub24x64 == nil || sub24x64.ContextSize != FloorMinContext || sub24x64.ModelID != "strata-qwen4-35b-a3b" {
		t.Fatalf("24/64 Slot 4 expected full-GPU Strata Qwen4 32K subagent, got %+v", sub24x64)
	}

	// Verify 8 GB tight Slot 1 does NOT falsely suggest parallel: 2.
	caps8Tight := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-8gb-16ram"})
	res8Tight := Solve(cat, caps8Tight, SolveOptions{})
	for _, r := range res8Tight.Recommendations {
		if r.Slot == SlotIntelligence && r.Parallel2Possible {
			t.Fatalf("8 GB tight Slot 1 should not claim Parallel2Possible, got note=%q", r.Parallel2Note)
		}
	}

	// 3. 16 GB VRAM + 64 GB RAM unlocks hypothetical Strata Qwen3.8-Flash-Next IQ2_XS in Slot 1 + Strata Qwen4 in Slots 2/4!
	caps16x64 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-16gb-64ram"})
	res16x64 := Solve(cat, caps16x64, SolveOptions{})
	if len(res16x64.Recommendations) < 3 {
		t.Fatalf("16GB+64RAM expected >=3 slots, got %d", len(res16x64.Recommendations))
	}
	var slot1_16x64 *Recommendation
	for i := range res16x64.Recommendations {
		if res16x64.Recommendations[i].Slot == SlotIntelligence {
			slot1_16x64 = &res16x64.Recommendations[i]
		}
	}
	if slot1_16x64 == nil || slot1_16x64.ModelID != "strata-qwen38-flash-next" || slot1_16x64.Quant.ID != "IQ2_XS" {
		t.Fatalf("expected hypothetical Strata Qwen3.8-Flash-Next IQ2_XS in Slot 1 on 16GB+64RAM, got %+v", slot1_16x64)
	}

	// 4. 128 GB DGX Spark puts DeepSeek-V4.1-Flash frontier pick in Slot 1 + Qwen4-35B-A3B Ultra 256K in Slot 2!
	capsSpark := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "dgx-spark-128gb"})
	resSpark := Solve(cat, capsSpark, SolveOptions{})
	hasDeepSeek := false
	for _, r := range resSpark.Recommendations {
		if strings.Contains(r.ModelID, "deepseek") {
			hasDeepSeek = true
		}
	}
	if !hasDeepSeek {
		t.Fatalf("expected DeepSeek-V4.1-Flash on 128 GB DGX Spark, got %+v", resSpark.Recommendations)
	}

	// 5. 16 GB Windows (32 GB RAM) has 3 distinct slots: Intelligence, High Context, and Max Speed!
	caps16 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-16gb-32ram"})
	res16 := Solve(cat, caps16, SolveOptions{})
	if len(res16.Recommendations) < 2 {
		t.Fatalf("16GB+32RAM expected >=2 slots, got %+v", res16.Recommendations)
	}

	// 6. 8 GB Floor fits cleanly without exceeding 6.5 GiB usable VRAM and delivers 32K IQ + 64K Context + Fast slots.
	caps8 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-8gb-16ram"})
	res8 := Solve(cat, caps8, SolveOptions{})
	if len(res8.Recommendations) < 2 {
		t.Fatal("expected valid 8 GB floor recommendations")
	}
	for _, r := range res8.Recommendations {
		if r.Memory.TotalEstVRAMMiB > caps8.Headroom.UsableVRAMMiB {
			t.Fatalf("8 GB recommendation %s exceeded usable VRAM (%d > %d)", r.ModelID, r.Memory.TotalEstVRAMMiB, caps8.Headroom.UsableVRAMMiB)
		}
	}

	// 7. Unified auto mode on 16 GB Blackwell picks Basalt where it fits and lets eligible engines compete cleanly without duplicates.
	blackwellTrue := true
	caps5080 := ApplyOverride(SystemCapabilities{}, HardwareOverride{
		VRAMGiB:   16,
		RAMGiB:    32,
		Vendor:    "nvidia",
		Blackwell: &blackwellTrue,
		OSProfile: OSProfileWindowsDesktop,
	})
	res5080 := Solve(cat, caps5080, SolveOptions{})
	if len(res5080.Recommendations) < 2 {
		t.Fatalf("16 GB Blackwell unified mode expected >=2 slots, got %d", len(res5080.Recommendations))
	}
	seenBase := map[string]bool{}
	for _, r := range res5080.Recommendations {
		if r.Slot == SlotAllRounder || r.Slot == SlotSubagent || r.Slot == SlotSharedPair || r.Slot == SlotPair {
			continue
		}
		bk := baseModelKey(r.ModelID)
		if seenBase[bk] {
			t.Fatalf("duplicate model across unified slots: %q in %+v", bk, res5080.Recommendations)
		}
		seenBase[bk] = true
	}

	// 8. 12 GB Blackwell skips Basalt cleanly since no <14 GB official Basalt pack exists yet.
	caps5070 := ApplyOverride(SystemCapabilities{}, HardwareOverride{
		VRAMGiB:   12,
		RAMGiB:    32,
		Vendor:    "nvidia",
		Blackwell: &blackwellTrue,
		OSProfile: OSProfileWindowsDesktop,
	})
	res5070 := Solve(cat, caps5070, SolveOptions{})
	if res5070.SelectedEngine == config.EngineBasalt || len(res5070.Recommendations) == 0 {
		t.Fatalf("12 GB Blackwell expected non-Basalt recommendations, got engine=%q count=%d", res5070.SelectedEngine, len(res5070.Recommendations))
	}
}

func TestSolveDetectsWeightsAcrossExtraModelsDirsIncludingPair(t *testing.T) {
	cat, err := LoadEmbeddedCatalog()
	if err != nil {
		t.Fatalf("LoadEmbeddedCatalog: %v", err)
	}

	tmp := t.TempDir()
	primaryDir := filepath.Join(tmp, "weights-c")
	extraDir := filepath.Join(tmp, "weights-e")
	if err := os.MkdirAll(primaryDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(extraDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Put Qwen4 Basalt in primary, and Glimmer NVFP4 + Gemma 4 12B / E4B in extra folder (mirroring C:\weights + E:\weights).
	qwenPath := filepath.Join(primaryDir, "Qwen4-35B-A3B-NVFP4.basalt")
	glimmerPath := filepath.Join(extraDir, "Muse-Glimmer-1.5-30B-NVFP4.basalt")
	gemma12bPath := filepath.Join(extraDir, "gemma-4-12b-it-UD-Q4_K_XL.gguf")
	gemma12bQ5Path := filepath.Join(extraDir, "gemma-4-12b-it-UD-Q5_K_XL.gguf")
	e4bPath := filepath.Join(extraDir, "gemma-4-E4B-it-UD-Q4_K_XL.gguf")
	for _, p := range []string{qwenPath, glimmerPath, gemma12bPath, gemma12bQ5Path, e4bPath} {
		if err := os.WriteFile(p, []byte("weights"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	caps5090 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-32gb-5090"})
	res := Solve(cat, caps5090, SolveOptions{
		ModelsDir:       primaryDir,
		ExtraModelsDirs: []string{extraDir},
	})

	var foundSlot1, foundShared bool
	for _, r := range res.Recommendations {
		if r.Slot == SlotIntelligence {
			foundSlot1 = true
			if !r.AlreadyDownloaded || r.LocalModelPath != glimmerPath {
				t.Fatalf("expected Slot 1 Glimmer detected in ExtraModelsDirs (%q), got downloaded=%v path=%q", glimmerPath, r.AlreadyDownloaded, r.LocalModelPath)
			}
		}
		if r.Slot == SlotSharedPair {
			foundShared = true
			if !r.AlreadyDownloaded || r.LocalModelPath != glimmerPath {
				t.Fatalf("expected Slot 5 Concurrent 2 Glimmer detected in ExtraModelsDirs (%q), got downloaded=%v path=%q", glimmerPath, r.AlreadyDownloaded, r.LocalModelPath)
			}
		}
		if r.Slot == SlotPair {
			t.Fatalf("unexpected removed SlotPair in 5090 recommendations: %+v", r)
		}
	}
	if !foundSlot1 || !foundShared {
		t.Fatalf("expected Slot 1 and Slot 5 Concurrent 2 in 5090 recommendations, got s1=%v shared=%v", foundSlot1, foundShared)
	}
}

func TestRecommendedYAMLCommentedConcurrencyAndAPIKey(t *testing.T) {
	cat, err := LoadEmbeddedCatalog()
	if err != nil {
		t.Fatal(err)
	}
	caps5090 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-32gb-5090"})
	res := Solve(cat, caps5090, SolveOptions{})
	if len(res.Recommendations) == 0 {
		t.Fatal("expected recommendations for win-32gb-5090")
	}

	var singleSlot, sharedPair *Recommendation
	for i := range res.Recommendations {
		r := &res.Recommendations[i]
		if r.Slot == SlotIntelligence && singleSlot == nil {
			singleSlot = r
		}
		if r.Slot == SlotSharedPair && sharedPair == nil {
			sharedPair = r
		}
	}
	if singleSlot == nil || sharedPair == nil {
		t.Fatalf("expected single-slot and shared_pair recs, got single=%v shared=%v", singleSlot != nil, sharedPair != nil)
	}

	// Single-slot recommended YAML has commented concurrency + commented API key line.
	wantSingleConc := "  # parallel: 2"
	wantSingleKey := "  # api-key-file: ${secret_file:engine_api_key}"
	if singleSlot.Engine == config.EngineBasalt {
		wantSingleConc = "  # max-running: 2"
	} else if singleSlot.Engine == config.EngineStrata {
		wantSingleKey = "  # api-key: ${secret:engine_api_key}"
	}
	if !strings.Contains(singleSlot.YAML, wantSingleConc) || !strings.Contains(singleSlot.YAML, wantSingleKey) {
		t.Fatalf("single-slot YAML missing %q or %q:\n%s", wantSingleConc, wantSingleKey, singleSlot.YAML)
	}
	// Uncommenting both must parse cleanly without duplicate keys.
	unSingle := strings.Replace(singleSlot.YAML, wantSingleConc, "  "+strings.TrimPrefix(wantSingleConc, "  # "), 1)
	unSingle = strings.Replace(unSingle, wantSingleKey, "  "+strings.TrimPrefix(wantSingleKey, "  # "), 1)
	if _, err := config.ParseRunConfigYAML(unSingle, singleSlot.SuggestedConfigID+"-un"); err != nil {
		t.Fatalf("uncommented single-slot YAML failed to parse: %v\n%s", err, unSingle)
	}

	// Shared-pair (Concurrent 2) YAML has ACTIVE concurrency=2 and commented API key line.
	wantSharedKey := "  # api-key-file: ${secret_file:engine_api_key}"
	if sharedPair.Engine == config.EngineStrata {
		wantSharedKey = "  # api-key: ${secret:engine_api_key}"
	}
	if !strings.Contains(sharedPair.YAML, wantSharedKey) {
		t.Fatalf("Concurrent 2 YAML missing %q:\n%s", wantSharedKey, sharedPair.YAML)
	}
	patchedShared := config.ApplyNetworkAndAuthDefaults(sharedPair.YAML, sharedPair.Engine, "0.0.0.0", 8082, true)
	if strings.Contains(patchedShared, wantSharedKey) {
		t.Fatalf("ApplyNetworkAndAuthDefaults left duplicate commented key in Concurrent 2 YAML:\n%s", patchedShared)
	}

	// RenderPairYAML also emits commented concurrency + commented API key in top-level args and commented concurrency in companion args.
	pairYAML := RenderPairYAML(*singleSlot, *singleSlot, caps5090, "", "", 8082)
	if !strings.Contains(pairYAML, wantSingleConc) || !strings.Contains(pairYAML, wantSingleKey) {
		t.Fatalf("RenderPairYAML missing %q or %q:\n%s", wantSingleConc, wantSingleKey, pairYAML)
	}
	if !strings.Contains(pairYAML, "  "+wantSingleConc) {
		t.Fatalf("RenderPairYAML companion.args missing indented %q:\n%s", "  "+wantSingleConc, pairYAML)
	}
	if _, err := config.ParseRunConfigYAML(pairYAML, "pair-consistency-test"); err != nil {
		t.Fatalf("RenderPairYAML output failed to parse: %v\n%s", err, pairYAML)
	}
}

func TestSlot0AllRounderVisionLlamaCppAndTiers(t *testing.T) {
	cat, err := LoadEmbeddedCatalog()
	if err != nil {
		t.Fatal(err)
	}

	tmp := t.TempDir()
	ggufPath := filepath.Join(tmp, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
	mmprojPath := filepath.Join(tmp, "mmproj-BF16.gguf")
	if err := os.WriteFile(ggufPath, []byte("gguf"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mmprojPath, []byte("mmproj"), 0o644); err != nil {
		t.Fatal(err)
	}

	caps5090 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-32gb-5090"})
	res := Solve(cat, caps5090, SolveOptions{
		Engine:    config.EngineLlamaCpp,
		ModelsDir: tmp,
	})
	if len(res.Recommendations) == 0 || res.Recommendations[0].Slot != SlotAllRounder {
		t.Fatalf("expected Slot 0 All-Rounder for llama.cpp on 5090, got %+v", res.Recommendations)
	}
	ar := res.Recommendations[0]
	if ar.ModelID != "llamacpp-qwen4-35b-a3b" || ar.Parallel != 2 || ar.ContextSize != 262144 || !ar.IncludeVision || ar.Memory.MMProjMiB != 960 {
		t.Fatalf("unexpected llama.cpp 5090 All-Rounder: %+v", ar)
	}
	if !ar.AlreadyDownloaded || ar.LocalMMProjPath != mmprojPath {
		t.Fatalf("expected AlreadyDownloaded=true and LocalMMProjPath=%q, got downloaded=%v mmproj=%q", mmprojPath, ar.AlreadyDownloaded, ar.LocalMMProjPath)
	}
	rc, err := config.ParseRunConfigYAML(ar.YAML, ar.SuggestedConfigID)
	if err != nil {
		t.Fatalf("ParseRunConfigYAML(All-Rounder): %v\n%s", err, ar.YAML)
	}
	if rc.MMProj != mmprojPath || rc.Args["parallel"] != 2 || rc.Args["ctx-size"] != 262144 {
		t.Fatalf("unexpected All-Rounder parsed config: mmproj=%q args=%+v", rc.MMProj, rc.Args)
	}

	// Missing mmproj-BF16.gguf must mark AlreadyDownloaded=false even when the GGUF exists.
	if err := os.Remove(mmprojPath); err != nil {
		t.Fatal(err)
	}
	resNoMM := Solve(cat, caps5090, SolveOptions{Engine: config.EngineLlamaCpp, ModelsDir: tmp})
	if resNoMM.Recommendations[0].AlreadyDownloaded {
		t.Fatalf("expected AlreadyDownloaded=false when mmproj-BF16.gguf is missing")
	}

	// Tighter tiers (16 GB / 12 GB) must still produce a valid in-budget Slot 0 All-Rounder.
	for _, presetID := range []string{"win-16gb-32ram", "win-12gb-32ram"} {
		caps := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: presetID})
		r := Solve(cat, caps, SolveOptions{})
		if len(r.Recommendations) == 0 || r.Recommendations[0].Slot != SlotAllRounder {
			t.Fatalf("preset %s missing Slot 0 All-Rounder", presetID)
		}
		a := r.Recommendations[0]
		if a.Memory.TotalEstVRAMMiB > a.Memory.UsableVRAMMiB || a.Parallel != 2 || !a.IncludeVision {
			t.Fatalf("preset %s invalid All-Rounder: %+v", presetID, a)
		}
	}
}

func TestCatalogHuggingFaceLinksLive(t *testing.T) {
	if os.Getenv("LLAMAWATCHER_VERIFY_CATALOG_URLS") != "1" {
		t.Skip("set LLAMAWATCHER_VERIFY_CATALOG_URLS=1 to verify live Hugging Face URLs")
	}
	cat, err := LoadEmbeddedCatalog()
	if err != nil {
		t.Fatal(err)
	}
	hc := &http.Client{Timeout: 15 * time.Second}
	checked := map[string]bool{}
	for _, m := range cat.Models {
		for _, q := range m.Quants {
			for _, f := range q.Files {
				segs := strings.Split(f.Path, "/")
				for i, s := range segs {
					segs[i] = url.PathEscape(s)
				}
				rawURL := "https://huggingface.co/" + q.Repo + "/resolve/main/" + strings.Join(segs, "/")
				if checked[rawURL] {
					continue
				}
				checked[rawURL] = true
				req, err := http.NewRequest(http.MethodHead, rawURL, nil)
				if err != nil {
					t.Fatalf("new req %s: %v", rawURL, err)
				}
				req.Header.Set("User-Agent", "LlamaWatcher-CatalogVerify")
				resp, err := hc.Do(req)
				if err != nil {
					t.Fatalf("HEAD %s failed: %v", rawURL, err)
				}
				_ = resp.Body.Close()
				if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusFound && resp.StatusCode != http.StatusTemporaryRedirect {
					t.Fatalf("HEAD %s returned HTTP %d", rawURL, resp.StatusCode)
				}
			}
		}
	}
}
