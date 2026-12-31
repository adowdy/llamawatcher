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

	// 1. RTX 5090 (32 GB) defaults to Basalt with Qwen4-35B-A3B NVFP4 flagship & >=128K context!
	caps5090 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-32gb-5090"})
	res5090 := Solve(cat, caps5090, SolveOptions{})
	if res5090.SelectedEngine != config.EngineBasalt {
		t.Fatalf("5090 SelectedEngine = %q, want basalt", res5090.SelectedEngine)
	}
	if len(res5090.Recommendations) != 3 {
		t.Fatalf("5090 basalt expected 3 slots, got %d", len(res5090.Recommendations))
	}
	if res5090.Recommendations[0].ModelID != "basalt-qwen4-35b-a3b" || res5090.Recommendations[0].ContextSize < 131072 {
		t.Fatalf("5090 flagship = %+v", res5090.Recommendations[0])
	}

	// 2. 16 GB VRAM + 64 GB RAM defaults to Strata with Qwen4-35B-A3B Compact + Qwen3.8-Flash-Next!
	caps16x64 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-16gb-64ram"})
	resStrata := Solve(cat, caps16x64, SolveOptions{})
	if resStrata.SelectedEngine != config.EngineStrata {
		t.Fatalf("16GB+64RAM SelectedEngine = %q, want strata", resStrata.SelectedEngine)
	}
	if len(resStrata.Recommendations) != 3 {
		t.Fatalf("16GB+64RAM strata expected 3 slots, got %d", len(resStrata.Recommendations))
	}
	if resStrata.Recommendations[0].ModelID != "strata-qwen4-35b-a3b" {
		t.Fatalf("expected Qwen4-35B-A3B flagship on Strata 16GB+64RAM, got %q", resStrata.Recommendations[0].ModelID)
	}

	// 3. 128 GB DGX Spark includes DeepSeek-V4.1-Flash frontier pick alongside Qwen4!
	capsSpark := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "dgx-spark-128gb"})
	resSpark := Solve(cat, capsSpark, SolveOptions{Engine: config.EngineStrata})
	hasDeepSeek := false
	for _, r := range resSpark.Recommendations {
		if strings.Contains(r.ModelID, "deepseek") {
			hasDeepSeek = true
		}
	}
	if !hasDeepSeek {
		t.Fatalf("expected DeepSeek-V4.1-Flash specialist on 128 GB DGX Spark, got %+v", resSpark.Recommendations)
	}

	// 4. 16 GB Windows llama.cpp unlocks a 32K High-Intelligence alternate (e.g. Gemma 4 26B or Qwen3.8-27B vs 64K 12B)!
	caps16 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-16gb-32ram"})
	res16 := Solve(cat, caps16, SolveOptions{Engine: config.EngineLlamaCpp})
	foundAlt := false
	for _, r := range res16.Recommendations {
		if r.ShortContextAlternate != nil {
			foundAlt = true
			if r.ShortContextAlternate.Variant != VariantHighIntel32K {
				t.Fatalf("unexpected alternate variant %q", r.ShortContextAlternate.Variant)
			}
		}
	}
	if !foundAlt {
		t.Fatalf("expected at least one 32K High-Intelligence alternate on 16 GB Windows llama.cpp; got %+v", res16.Recommendations)
	}

	// 5. 8 GB Floor fits cleanly without exceeding 6.5 GiB usable VRAM.
	caps8 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-8gb-16ram"})
	res8 := Solve(cat, caps8, SolveOptions{Engine: config.EngineLlamaCpp})
	if len(res8.Recommendations) == 0 {
		t.Fatal("expected valid 8 GB floor recommendations")
	}
	for _, r := range res8.Recommendations {
		if r.Memory.TotalEstVRAMMiB > caps8.Headroom.UsableVRAMMiB {
			t.Fatalf("8 GB recommendation %s exceeded usable VRAM (%d > %d)", r.ModelID, r.Memory.TotalEstVRAMMiB, caps8.Headroom.UsableVRAMMiB)
		}
	}

	// 6. Unified auto mode on 16 GB Blackwell picks Basalt flagship and backfills empty slots cleanly without duplicate models.
	blackwellTrue := true
	caps5080 := ApplyOverride(SystemCapabilities{}, HardwareOverride{
		VRAMGiB:   16,
		RAMGiB:    32,
		Vendor:    "nvidia",
		Blackwell: &blackwellTrue,
		OSProfile: OSProfileWindowsDesktop,
	})
	res5080 := Solve(cat, caps5080, SolveOptions{})
	if res5080.SelectedEngine != config.EngineBasalt {
		t.Fatalf("16 GB Blackwell SelectedEngine = %q, want basalt", res5080.SelectedEngine)
	}
	if len(res5080.Recommendations) != 3 {
		t.Fatalf("16 GB Blackwell unified mode expected 3 slots, got %d", len(res5080.Recommendations))
	}
	if res5080.Recommendations[0].Engine != config.EngineBasalt {
		t.Fatalf("16 GB Blackwell flagship expected basalt, got %q", res5080.Recommendations[0].Engine)
	}
	seenBase := map[string]bool{}
	for _, r := range res5080.Recommendations {
		bk := baseModelKey(r.ModelID)
		if seenBase[bk] {
			t.Fatalf("duplicate model across unified slots: %q in %+v", bk, res5080.Recommendations)
		}
		seenBase[bk] = true
	}

	// 7. 12 GB Blackwell falls back cleanly to llama.cpp since no <14 GB official Basalt pack exists yet.
	caps5070 := ApplyOverride(SystemCapabilities{}, HardwareOverride{
		VRAMGiB:   12,
		RAMGiB:    32,
		Vendor:    "nvidia",
		Blackwell: &blackwellTrue,
		OSProfile: OSProfileWindowsDesktop,
	})
	res5070 := Solve(cat, caps5070, SolveOptions{})
	if res5070.SelectedEngine != config.EngineLlamaCpp || len(res5070.Recommendations) == 0 {
		t.Fatalf("12 GB Blackwell expected llama.cpp recommendations, got engine=%q count=%d", res5070.SelectedEngine, len(res5070.Recommendations))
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
