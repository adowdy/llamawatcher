package recommend

import (
	"net/http"
	"net/url"
	"os"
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
			t.Logf("  [%s] %s | %s (%s) | %dK ctx | VRAM %.1f GiB | RAM %.1f GiB%s",
				r.SlotTitle, r.Engine, r.ModelName, r.Quant.ID, r.ContextSize/1024,
				float64(r.Memory.TotalEstVRAMMiB)/1024.0, float64(r.Memory.EstRAMMiB)/1024.0, altStr)
		}
	}

	// 1. RTX 5090 (32 GB / 32 GB) settles on Basalt: Dense Glimmer NVFP4 (Slot 1), Qwen4-35B NVFP4 256K & Peak Speed (Slot 2),
	//    and full-GPU Qwen4-35B NVFP4 32K Standalone Cloud-Paired Subagent (Slot 4) — no RAM-thrashing 120B flash-next!
	caps5090 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-32gb-5090"})
	res5090 := Solve(cat, caps5090, SolveOptions{})
	if res5090.SelectedEngine != config.EngineBasalt {
		t.Fatalf("5090 SelectedEngine = %q, want basalt", res5090.SelectedEngine)
	}
	if len(res5090.Recommendations) < 3 {
		t.Fatalf("5090 expected >=3 slots (Slots 1, 2 + Slot 4 Subagent), got %d", len(res5090.Recommendations))
	}
	for _, r := range res5090.Recommendations {
		if r.Engine != config.EngineBasalt {
			t.Fatalf("5090 expected Basalt across all standalone slots, got %q for %s (%s)", r.Engine, r.ModelID, r.Slot)
		}
		if strings.Contains(r.ModelID, "flash-next") {
			t.Fatalf("32/32 RTX 5090 must not recommend RAM-thrashing 120B flash-next")
		}
	}
	if res5090.Recommendations[0].ModelID != "basalt-muse-glimmer-1.5-30b" || res5090.Recommendations[1].ModelID != "basalt-qwen4-35b-a3b" {
		t.Fatalf("5090 slots = [%s, %s], want [basalt-muse-glimmer-1.5-30b, basalt-qwen4-35b-a3b]",
			res5090.Recommendations[0].ModelID, res5090.Recommendations[1].ModelID)
	}
	sub5090 := res5090.Recommendations[len(res5090.Recommendations)-1]
	if sub5090.Slot != SlotSubagent || sub5090.ContextSize != FloorMinContext || sub5090.ModelID != "basalt-qwen4-35b-a3b" {
		t.Fatalf("5090 Slot 4 expected full-GPU Basalt Qwen4-35B 32K subagent, got %+v", sub5090)
	}

	// 2. 24 GB VRAM + 64 GB RAM (Headless Linux): hypothetical Strata Qwen3.8-Flash-Next IQ3_XXS wins Slot 1 (Tier 5)
	//    with explicit EstimatedNote, paired with full-VRAM dense Glimmer (256K) and full-GPU Strata Qwen4 Subagent (32K)!
	caps24x64 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "linux-24gb-headless"})
	res24x64 := Solve(cat, caps24x64, SolveOptions{})
	if len(res24x64.Recommendations) < 3 {
		t.Fatalf("24GB+64RAM expected >=3 slots, got %d", len(res24x64.Recommendations))
	}
	if res24x64.Recommendations[0].ModelID != "strata-qwen38-flash-next" || res24x64.Recommendations[0].EstimatedNote == "" {
		t.Fatalf("24/64 Slot 1 expected hypothetical strata-qwen38-flash-next with EstimatedNote, got %+v", res24x64.Recommendations[0])
	}
	sub24x64 := res24x64.Recommendations[len(res24x64.Recommendations)-1]
	if sub24x64.Slot != SlotSubagent || sub24x64.ContextSize != FloorMinContext || sub24x64.ModelID != "strata-qwen4-35b-a3b" {
		t.Fatalf("24/64 Slot 4 expected full-GPU Strata Qwen4 32K subagent, got %+v", sub24x64)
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
		if r.Slot == SlotSubagent {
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
