package recommend

import (
	"embed"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/adowdy/llamawatcher/internal/bench"
)

//go:embed catalog.json
var catalogFS embed.FS

// CatalogFile describes one Hugging Face file inside a quant download.
type CatalogFile struct {
	Path      string `json:"path"`
	SizeBytes int64  `json:"size_bytes"`
}

// MMProjSpec describes an optional multimodal vision projector sidecar.
type MMProjSpec struct {
	Repo      string `json:"repo"`
	File      string `json:"file"`
	SizeBytes int64  `json:"size_bytes"`
	VRAMMiB   int    `json:"vram_mib"`
}

// VerifiedBenchmark holds real empirical measurements captured on target hardware (e.g. RTX 5090 calibration).
type VerifiedBenchmark struct {
	TargetTier        string   `json:"target_tier"`                   // e.g. 8gb, 12gb, 16gb, 24gb, 32gb
	MeasuredHardware  string   `json:"measured_hardware"`             // e.g. "RTX 5090 (GPU 0)"
	ContextSize       int      `json:"context_size"`
	KVDtype           string   `json:"kv_dtype"`
	PeakVRAMMiB       int      `json:"peak_vram_mib"`
	PeakRAMMiB        int      `json:"peak_ram_mib,omitempty"`
	SuiteID           string   `json:"suite_id"`
	Intelligence      float64  `json:"intelligence"`
	SpeedScore        float64  `json:"speed_score"`
	Efficiency        float64  `json:"efficiency"`
	ValueScore        float64  `json:"value_score"`
	AvgGenTPS         float64              `json:"avg_gen_tps"`
	AvgPromptTPS      float64              `json:"avg_prompt_tps,omitempty"`
	SpeedTier         *bench.SpeedTierInfo `json:"speed_tier,omitempty"`
	Flags             []string             `json:"flags,omitempty"`
	Notes             string   `json:"notes,omitempty"`
}

// QuantOption represents one community sweet-spot quantization build of a catalog model.
type QuantOption struct {
	ID                 string              `json:"id"`
	Label              string              `json:"label"`
	Repo               string              `json:"repo"`
	Files              []CatalogFile       `json:"files"`
	TotalSizeBytes     int64               `json:"total_size_bytes"`
	GPUWeightsMiB      int                 `json:"gpu_weights_mib"`       // Resident VRAM required when fully GPU-loaded (or minimum hot pool for RAM-offload models)
	RAMWeightsMiB      int                 `json:"ram_weights_mib"`       // System RAM required (e.g. PLE table or CPU-streamed experts)
	QualityRank        int                 `json:"quality_rank"`          // Higher = better precision within this model
	Q4SweetSpot        bool                `json:"q4_sweet_spot"`         // True for Q4/NVFP4/IQ4 quants optimizing real-world time-to-task-completion
	MinUsableVRAMMiB   int                 `json:"min_usable_vram_mib"`
	MinUsableRAMMiB    int                 `json:"min_usable_ram_mib,omitempty"`
	MaxContextTokens   int                 `json:"max_context_tokens"`
	StrataFamily       string              `json:"strata_family,omitempty"`
	StrataModel        string              `json:"strata_model,omitempty"`
	LocalFilenameHints []string            `json:"local_filename_hints,omitempty"`
	VerifiedBenchmarks []VerifiedBenchmark `json:"verified_benchmarks,omitempty"`
}

// CatalogModel describes one curated model family entry for a specific engine and recommendation slot.
type CatalogModel struct {
	ID                  string            `json:"id"`
	Name                string            `json:"name"`
	Family              string            `json:"family"`
	Engine              string            `json:"engine"` // llama.cpp | basalt | strata
	Slot                string            `json:"slot"`   // flagship | fast | specialist
	SlotTitle           string            `json:"slot_title"`
	Summary             string            `json:"summary"`
	Architecture        string            `json:"architecture"` // moe | dense
	ActiveParamsB       float64           `json:"active_params_b"`
	TotalParamsB        float64           `json:"total_params_b"`
	IntelligenceTier    int               `json:"intelligence_tier"` // 1=8GB floor, 2=12GB, 3=16GB, 4=24-32GB flagship, 5=128GB+/high-RAM frontier
	KVMiBPer1KFP16      float64           `json:"kv_mib_per_1k_fp16"`
	KVMiBPer1KQ8        float64           `json:"kv_mib_per_1k_q8"`
	KVMiBPer1KQ4        float64           `json:"kv_mib_per_1k_q4"`
	RuntimeOverheadMiB  int               `json:"runtime_overhead_mib"`
	SupportsRAMOffload  bool              `json:"supports_ram_offload,omitempty"`
	UnifiedPreferred    bool              `json:"unified_preferred,omitempty"`
	MMProj              *MMProjSpec       `json:"mmproj,omitempty"`
	HarnessArgs         map[string]any    `json:"harness_args,omitempty"`
	HarnessEnv          map[string]string `json:"harness_env,omitempty"`
	PreferredKVDtype    string            `json:"preferred_kv_dtype"`          // q8_0 | int8 | fp8 | bf16
	FallbackKVDtype     string            `json:"fallback_kv_dtype,omitempty"` // q4_0 | int8
	MinHarnessContext   int               `json:"min_harness_context"`         // 32768 or 65536
	Quants              []QuantOption     `json:"quants"`
}

// Catalog is the versioned root model catalog embedded in LlamaWatcher (and optionally overridden on disk).
type Catalog struct {
	SchemaVersion int            `json:"schema_version"`
	UpdatedAt     string         `json:"updated_at"`
	Notes         string         `json:"notes,omitempty"`
	Models        []CatalogModel `json:"models"`
}

// LoadCatalog reads the embedded catalog.json, applying an optional override at overridePath if present.
func LoadCatalog(overridePath string) (*Catalog, error) {
	if p := strings.TrimSpace(overridePath); p != "" {
		if data, err := os.ReadFile(p); err == nil {
			var custom Catalog
			if jerr := json.Unmarshal(data, &custom); jerr == nil && len(custom.Models) > 0 {
				if verr := ValidateCatalog(&custom); verr == nil {
					return &custom, nil
				}
			}
		}
	}
	return LoadEmbeddedCatalog()
}

// LoadEmbeddedCatalog parses the compiled-in catalog.json.
func LoadEmbeddedCatalog() (*Catalog, error) {
	data, err := catalogFS.ReadFile("catalog.json")
	if err != nil {
		return nil, fmt.Errorf("read embedded catalog.json: %w", err)
	}
	var cat Catalog
	if err := json.Unmarshal(data, &cat); err != nil {
		return nil, fmt.Errorf("parse embedded catalog.json: %w", err)
	}
	if err := ValidateCatalog(&cat); err != nil {
		return nil, err
	}
	return &cat, nil
}

// DefaultCatalogOverridePath returns <baseDir>/data/catalog_override.json.
func DefaultCatalogOverridePath(baseDir string) string {
	if strings.TrimSpace(baseDir) == "" {
		return ""
	}
	return filepath.Join(baseDir, "data", "catalog_override.json")
}

// ValidateCatalog checks structural integrity of catalog models and quants.
func ValidateCatalog(cat *Catalog) error {
	if cat == nil {
		return fmt.Errorf("catalog is nil")
	}
	if cat.SchemaVersion <= 0 {
		return fmt.Errorf("catalog schema_version must be positive")
	}
	if len(cat.Models) == 0 {
		return fmt.Errorf("catalog has no models")
	}
	seenModel := map[string]bool{}
	for _, m := range cat.Models {
		if strings.TrimSpace(m.ID) == "" {
			return fmt.Errorf("catalog model has empty id")
		}
		if seenModel[m.ID] {
			return fmt.Errorf("duplicate catalog model id %q", m.ID)
		}
		seenModel[m.ID] = true
		if m.Engine != "llama.cpp" && m.Engine != "basalt" && m.Engine != "strata" {
			return fmt.Errorf("model %q has unsupported engine %q", m.ID, m.Engine)
		}
		if m.Slot != "flagship" && m.Slot != "fast" && m.Slot != "specialist" {
			return fmt.Errorf("model %q has unsupported slot %q", m.ID, m.Slot)
		}
		if len(m.Quants) == 0 {
			return fmt.Errorf("model %q has no quants", m.ID)
		}
		if m.KVMiBPer1KQ8 <= 0 {
			return fmt.Errorf("model %q missing kv_mib_per_1k_q8", m.ID)
		}
		for _, q := range m.Quants {
			if q.ID == "" || q.Repo == "" || len(q.Files) == 0 {
				return fmt.Errorf("model %q quant %q missing id/repo/files", m.ID, q.ID)
			}
			if q.GPUWeightsMiB <= 0 {
				return fmt.Errorf("model %q quant %q missing gpu_weights_mib", m.ID, q.ID)
			}
			for _, f := range q.Files {
				if f.Path == "" || f.SizeBytes <= 0 {
					return fmt.Errorf("model %q quant %q has invalid file entry %+v", m.ID, q.ID, f)
				}
			}
		}
	}
	return nil
}
