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
				if rec.Parallel != 1 {
					t.Fatalf("preset=%s engine=%s model=%s parallel=%d, want 1", preset.ID, eng, rec.ModelID, rec.Parallel)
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

	// 1. RTX 5090 (32 GB / 32 GB) settles on Basalt for Slots 1, 2, 4 + Slot 5 Dual-Model Pair
	//    (Basalt Glimmer 30B Planner + verified llama.cpp Gemma 4 E4B 32K Co-Resident Subagent)!
	caps5090 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-32gb-5090"})
	res5090 := Solve(cat, caps5090, SolveOptions{})
	if res5090.SelectedEngine != config.EngineBasalt {
		t.Fatalf("5090 SelectedEngine = %q, want basalt", res5090.SelectedEngine)
	}
	if len(res5090.Recommendations) < 4 {
		t.Fatalf("5090 expected >=4 slots (Slots 1, 2, 4 + Slot 5 Pair), got %d", len(res5090.Recommendations))
	}
	var sub5090, shared5090, pair5090 *Recommendation
	for i := range res5090.Recommendations {
		r := &res5090.Recommendations[i]
		if r.Slot != SlotPair && r.Engine != config.EngineBasalt {
			t.Fatalf("5090 expected Basalt across all standalone & shared-weights slots, got %q for %s (%s)", r.Engine, r.ModelID, r.Slot)
		}
		if strings.Contains(r.ModelID, "flash-next") {
			t.Fatalf("32/32 RTX 5090 must not recommend RAM-thrashing 120B flash-next")
		}
		if r.Slot == SlotSubagent {
			sub5090 = r
		}
		if r.Slot == SlotSharedPair {
			shared5090 = r
		}
		if r.Slot == SlotPair {
			pair5090 = r
		}
	}
	if res5090.Recommendations[0].ModelID != "basalt-muse-glimmer-1.5-30b" || res5090.Recommendations[1].ModelID != "basalt-qwen4-35b-a3b" {
		t.Fatalf("5090 slots = [%s, %s], want [basalt-muse-glimmer-1.5-30b, basalt-qwen4-35b-a3b]",
			res5090.Recommendations[0].ModelID, res5090.Recommendations[1].ModelID)
	}
	if sub5090 == nil || sub5090.ContextSize != FloorMinContext || sub5090.ModelID != "basalt-qwen4-35b-a3b" {
		t.Fatalf("5090 Slot 4 expected full-GPU Basalt Qwen4-35B 32K subagent, got %+v", sub5090)
	}
	if shared5090 == nil || shared5090.ModelID != "basalt-muse-glimmer-1.5-30b" || shared5090.Parallel != 2 || shared5090.PerSlotContext != 131072 {
		t.Fatalf("5090 Slot 5 expected Shared-Weights Basalt Glimmer 2x128K P2, got %+v", shared5090)
	}
	sharedRC, serr := config.ParseRunConfigYAML(shared5090.YAML, shared5090.SuggestedConfigID)
	if serr != nil || !sharedRC.IsSharedPair() || sharedRC.SubagentProfile.ReasoningEffort != "low" {
		t.Fatalf("5090 Slot 5 Shared-Weights YAML invalid: err=%v rc=%+v\n%s", serr, sharedRC, shared5090.YAML)
	}
	if pair5090 == nil || pair5090.PairCompanion == nil {
		t.Fatalf("5090 expected Slot 6 Dual-Model Pair, got %+v", res5090.Recommendations)
	}
	if baseModelKey(pair5090.PairCompanion.ModelID) == baseModelKey(pair5090.ModelID) || pair5090.Memory.TotalEstVRAMMiB > caps5090.Headroom.UsableVRAMMiB {
		t.Fatalf("5090 Slot 6 expected DISTINCT companion model within usable VRAM, got planner=%s companion=%s combined=%d usable=%d",
			pair5090.ModelID, pair5090.PairCompanion.ModelID, pair5090.Memory.TotalEstVRAMMiB, caps5090.Headroom.UsableVRAMMiB)
	}
	if !sub5090.Parallel2Possible || sub5090.Parallel != 1 || sub5090.Parallel2Note == "" {
		t.Fatalf("5090 Slot 4 expected Parallel2Possible=true with Parallel=1 baseline, got possible=%v parallel=%d note=%q",
			sub5090.Parallel2Possible, sub5090.Parallel, sub5090.Parallel2Note)
	}
	pairRC, perr := config.ParseRunConfigYAML(pair5090.YAML, pair5090.SuggestedConfigID)
	if perr != nil || !pairRC.IsPair() {
		t.Fatalf("5090 Slot 6 YAML did not parse as a valid pair config: err=%v\n%s", perr, pair5090.YAML)
	}

	// 2. 24 GB VRAM + 64 GB RAM (Headless Linux): hypothetical Strata Qwen3.8-Flash-Next IQ3_XXS wins Slot 1 (Tier 5)
	//    with explicit EstimatedNote, full-GPU Strata Qwen4 Subagent (Slot 4), AND Slot 5 Pair!
	caps24x64 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "linux-24gb-headless"})
	res24x64 := Solve(cat, caps24x64, SolveOptions{})
	if len(res24x64.Recommendations) < 4 {
		t.Fatalf("24GB+64RAM expected >=4 slots (incl. Slot 5 Pair), got %d", len(res24x64.Recommendations))
	}
	if res24x64.Recommendations[0].ModelID != "strata-qwen38-flash-next" || res24x64.Recommendations[0].EstimatedNote == "" {
		t.Fatalf("24/64 Slot 1 expected hypothetical strata-qwen38-flash-next with EstimatedNote, got %+v", res24x64.Recommendations[0])
	}
	var sub24x64, pair24x64 *Recommendation
	for i := range res24x64.Recommendations {
		if res24x64.Recommendations[i].Slot == SlotSubagent {
			sub24x64 = &res24x64.Recommendations[i]
		}
		if res24x64.Recommendations[i].Slot == SlotPair {
			pair24x64 = &res24x64.Recommendations[i]
		}
	}
	if sub24x64 == nil || sub24x64.ContextSize != FloorMinContext || sub24x64.ModelID != "strata-qwen4-35b-a3b" {
		t.Fatalf("24/64 Slot 4 expected full-GPU Strata Qwen4 32K subagent, got %+v", sub24x64)
	}
	if pair24x64 == nil || pair24x64.PairCompanion == nil || pair24x64.PairCompanion.ModelID != "llamacpp-muse-glimmer-1.5-30b" {
		t.Fatalf("24/64 expected Slot 5 Dual-Model Pair with coding-reliable Glimmer 30B GSQ-RCO subagent, got %+v", pair24x64)
	}

	// Verify 8 GB tight Slot 1 does NOT falsely suggest parallel: 2.
	caps8Tight := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-8gb-16ram"})
	res8Tight := Solve(cat, caps8Tight, SolveOptions{})
	if len(res8Tight.Recommendations) > 0 && res8Tight.Recommendations[0].Parallel2Possible {
		t.Fatalf("8 GB tight Slot 1 should not claim Parallel2Possible, got note=%q", res8Tight.Recommendations[0].Parallel2Note)
	}

	// 3. 16 GB VRAM + 64 GB RAM unlocks hypothetical Strata Qwen3.8-Flash-Next IQ2_XS in Slot 1 + Strata Qwen4 in Slots 2/4!
	caps16x64 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-16gb-64ram"})
	res16x64 := Solve(cat, caps16x64, SolveOptions{})
	if len(res16x64.Recommendations) < 3 {
		t.Fatalf("16GB+64RAM expected >=3 slots, got %d", len(res16x64.Recommendations))
	}
	if res16x64.Recommendations[0].ModelID != "strata-qwen38-flash-next" || res16x64.Recommendations[0].Quant.ID != "IQ2_XS" {
		t.Fatalf("expected hypothetical Strata Qwen3.8-Flash-Next IQ2_XS in Slot 1 on 16GB+64RAM, got %+v", res16x64.Recommendations[0])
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
		if r.Slot == SlotSubagent || r.Slot == SlotSharedPair || r.Slot == SlotPair {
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

	var foundSlot1, foundShared, foundPair bool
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
				t.Fatalf("expected Slot 5 Shared-Weights Glimmer detected in ExtraModelsDirs (%q), got downloaded=%v path=%q", glimmerPath, r.AlreadyDownloaded, r.LocalModelPath)
			}
		}
		if r.Slot == SlotPair {
			foundPair = true
			if !r.AlreadyDownloaded || r.LocalModelPath != glimmerPath {
				t.Fatalf("expected Slot 6 Pair Planner detected in ExtraModelsDirs (%q), got downloaded=%v path=%q", glimmerPath, r.AlreadyDownloaded, r.LocalModelPath)
			}
			if r.PairCompanion == nil || !r.PairCompanion.AlreadyDownloaded || r.PairCompanion.LocalModelPath == "" {
				t.Fatalf("expected Slot 6 Pair Subagent detected in ExtraModelsDirs, got %+v", r.PairCompanion)
			}
		}
	}
	if !foundSlot1 || !foundShared || !foundPair {
		t.Fatalf("expected Slot 1, Slot 5 SharedPair, and Slot 6 Pair in 5090 recommendations, got s1=%v shared=%v pair=%v", foundSlot1, foundShared, foundPair)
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
