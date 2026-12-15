package config

import (
	"strings"
	"testing"
)

const sampleHelpOutput = `----- common params -----

-c,    --ctx-size N                     size of the prompt context (default: 0, 0 = loaded from model)
                                        (env: LLAMA_ARG_CTX_SIZE)
-fa,   --flash-attn [on|off|auto]       set Flash Attention use ('on', 'off', or 'auto', default: 'auto')
                                        (env: LLAMA_ARG_FLASH_ATTN)
--perf, --no-perf                       whether to enable internal libllama performance timings (default:
                                        false)
-ngl,  --n-gpu-layers N                 max. number of layers to store in VRAM

----- speculative decoding -----

--spec-type TYPE                        speculative decoding method (default: none)
--spec-draft-n-max N                    Maximum number of tokens to predict ahead in each drafting step.
`

func TestParseHelpOutputAndValidate(t *testing.T) {
	schema := ParseHelpOutput(sampleHelpOutput, "version: 1.1.1-dev (build 13171)")
	schema.Available = true

	if schema.Version != "version: 1.1.1-dev (build 13171)" {
		t.Fatalf("unexpected version: %q", schema.Version)
	}
	ctxDoc := schema.Flags["ctx-size"]
	if ctxDoc == nil || ctxDoc.ValueHint != "N" || ctxDoc.EnvVar != "LLAMA_ARG_CTX_SIZE" {
		t.Fatalf("unexpected ctx-size doc: %+v", ctxDoc)
	}
	if !strings.Contains(ctxDoc.Description, "size of the prompt context") {
		t.Fatalf("missing ctx-size description: %q", ctxDoc.Description)
	}
	if schema.Aliases["c"] != "ctx-size" || schema.Aliases["no-perf"] != "perf" {
		t.Fatalf("unexpected aliases map: %+v", schema.Aliases)
	}

	specTypeDoc := schema.Flags["spec-type"]
	if specTypeDoc == nil || specTypeDoc.EnumValues["draft-mtp"] == "" {
		t.Fatalf("expected curated enum docs on spec-type: %+v", specTypeDoc)
	}
	draftMaxDoc := schema.Flags["spec-draft-n-max"]
	if draftMaxDoc == nil || !strings.Contains(draftMaxDoc.Description, "Maximum number of tokens to predict ahead") {
		t.Fatalf("unexpected spec-draft-n-max doc: %+v", draftMaxDoc)
	}

	rc := RunConfig{
		Args: map[string]any{
			"ctx-size":         32768,
			"fa":               "on",
			"no-perf":          true,
			"spec-draft-n-max": 4,
			"ctx-siz":          1024, // typo!
		},
	}
	warnings := ValidateArgsAgainstSchema(rc, schema)
	if len(warnings) != 1 {
		t.Fatalf("expected 1 warning for unknown flag, got %v", warnings)
	}
	if !strings.Contains(warnings[0], `Flag "ctx-siz"`) || !strings.Contains(warnings[0], `did you mean "ctx-size"`) {
		t.Fatalf("expected helpful suggestion in warning, got %q", warnings[0])
	}
}
