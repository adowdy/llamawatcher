package config

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

const EngineStrata = "strata"

// StrataForegroundBridgeFile is installed beside strata.py in managed Strata runtimes so
// LlamaWatcher can prepare model/engine configs via Strata's LaunchRunner and then run
// `strata serve` in the foreground under direct process supervision (Job Object / PGID).
const StrataForegroundBridgeFile = "lw_strata_foreground.py"

// StrataForegroundBridgeScript is the Python foreground launcher written into managed Strata runtimes.
const StrataForegroundBridgeScript = `import os
import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

control_root = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(control_root).lower() == "bin":
    control_root = os.path.dirname(control_root)
if os.path.isfile(os.path.join(control_root, "strata.py")) and control_root not in sys.path:
    sys.path.insert(0, control_root)

from strata_cli.cli import main as cli_main, parser
from strata_cli.launch import cmd as launch_cmd, settings as S
from strata_cli.launch.catalog import Catalog
from strata_cli.launch.runner import LaunchError, Runner


def main(argv):
    if argv and argv[0] == "serve":
        return cli_main(argv)

    host_override = None
    filtered = []
    i = 0
    while i < len(argv):
        if argv[i] == "--lw-host" and i + 1 < len(argv):
            host_override = argv[i + 1]
            i += 2
            continue
        filtered.append(argv[i])
        i += 1

    ap = parser()
    a, extras = ap.parse_known_args(["launch", "--no-tui", "--yes", *filtered])
    if extras:
        sys.stderr.write("strata: unrecognized arguments: " + " ".join(extras) + "\n")
        return 2

    catalog = Catalog()
    s, notices = launch_cmd.settings_from_args(a, catalog)
    runner = Runner(
        s,
        catalog=catalog,
        emit=launch_cmd._printer(False),
        feed=a.feed,
        assume_yes=True,
        confirm=lambda *_: True,
    )
    try:
        runner.check_own_files()
    except LaunchError as e:
        sys.stderr.write(f"strata: {e.text}" + (f" {e.next}" if e.next else "") + "\n")
        return e.code or 2

    s, notes = launch_cmd.apply_defaults(s, catalog)
    all_notes = [*notices, *notes]
    errors = [n for n in all_notes if n.level == "error"]
    if errors:
        sys.stderr.write(f"strata: {errors[0].line()}\n")
        return 2
    if not s.name:
        s.name = S.unnamed_hy4_gguf_name(s) or f"{s.model or 'model'} {S.context_label(s.context)}"
    runner.s = s

    try:
        res = runner.run(start=False)
    except LaunchError as e:
        sys.stderr.write(f"strata: {e.text}" + (f" {e.next}" if e.next else "") + "\n")
        return e.code or 5

    if res.engine_problem:
        sys.stderr.write(f"strata: {res.final_text or res.engine_problem}\n")
        return 5

    serve_argv = ["serve", "--config", res.config]
    bind_host = host_override
    if not bind_host:
        if s.listen:
            bind_host = s.listen
        elif s.access == "local":
            bind_host = "127.0.0.1"
        else:
            bind_host = "0.0.0.0"
    serve_argv += ["--host", bind_host]
    if s.port:
        serve_argv += ["--port", str(s.port)]
    if s.parallel:
        serve_argv += ["--parallel", str(s.parallel)]
    return cli_main(serve_argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
`

type strataAdapter struct{}

func init() {
	RegisterEngine(&strataAdapter{})
}

func defaultStrataBinary() string {
	if runtime.GOOS == "windows" {
		return "strata.cmd"
	}
	return "strata"
}

func defaultStrataRuntimeDir() string {
	if runtime.GOOS == "windows" {
		if local := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); local != "" {
			return filepath.Join(local, "LlamaWatcher", "runtimes", "strata")
		}
		return `C:\strata`
	}
	return "/usr/local/bin"
}

func (a *strataAdapter) Info() EngineInfo {
	return EngineInfo{
		ID:                EngineStrata,
		Name:              "Strata (Tiered MoE)",
		ShortName:         "Strata",
		Description:       "Cross-vendor tiered VRAM/RAM/SSD MoE engine (.strata packs & GGUF) for NVIDIA, AMD, Intel Arc, and Apple Silicon.",
		ModelExtensions:   []string{".strata", ".gguf"},
		HardwareNote:      "Runs large MoE models across GPU VRAM + system RAM on NVIDIA (CUDA 12/13), AMD (HIP), Intel Arc (SYCL), and Apple Silicon (Metal).",
		IsDefault:         false,
		SupportsMMProj:    false,
		DefaultTemplateID: "strata-moe",
		Defaults: EngineDefaults{
			RuntimeDir: defaultStrataRuntimeDir(),
			Binary:     defaultStrataBinary(),
			HealthPath: "/health",
			Host:       "127.0.0.1",
			Port:       8080,
		},
	}
}

func (a *strataAdapter) DefaultBinary() string {
	return defaultStrataBinary()
}

func (a *strataAdapter) ResolveRuntimeDir(app AppConfig, rc RunConfig) string {
	if dir := strings.TrimSpace(rc.RuntimeDir); dir != "" {
		return ResolveRuntimeDirShorthand(app, EngineStrata, dir)
	}
	fallback := defaultStrataRuntimeDir()
	if app.Defaults.EngineRuntimeDirs != nil {
		if dir := strings.TrimSpace(app.Defaults.EngineRuntimeDirs[EngineStrata]); dir != "" {
			fallback = dir
		}
	}
	bin := strings.TrimSpace(rc.Binary)
	if bin == "" {
		bin = a.DefaultBinary()
	}
	return ResolveDefaultRuntimeDir(app, EngineStrata, bin, fallback)
}

func strataBundledPython(runtimeDir string) string {
	if strings.TrimSpace(runtimeDir) == "" {
		return ""
	}
	candidates := []string{
		filepath.Join(runtimeDir, "python", "python.exe"),
		filepath.Join(runtimeDir, "python", "bin", "python3"),
		filepath.Join(runtimeDir, "python", "bin", "python"),
		filepath.Join(runtimeDir, ".venv", "Scripts", "python.exe"),
		filepath.Join(runtimeDir, ".venv", "bin", "python3"),
	}
	for _, p := range candidates {
		if info, err := os.Stat(p); err == nil && !info.IsDir() {
			return p
		}
	}
	return ""
}

func resolveStrataModelPath(app AppConfig, raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	// Strata accepts either a single file (.gguf / .strata) or a directory of shards.
	if info, err := os.Stat(trimmed); err == nil && info.IsDir() {
		return trimmed
	}
	if modelsDir := strings.TrimSpace(app.Defaults.ModelsDir); modelsDir != "" && !filepath.IsAbs(trimmed) {
		candDir := filepath.Join(modelsDir, filepath.FromSlash(trimmed))
		if info, err := os.Stat(candDir); err == nil && info.IsDir() {
			return candDir
		}
	}
	return ResolveModelPath(app, trimmed)
}

func (a *strataAdapter) BuildCommand(app AppConfig, rc RunConfig) CommandPreview {
	runtimeDir := a.ResolveRuntimeDir(app, rc)
	binary := strings.TrimSpace(rc.Binary)
	if binary == "" {
		binary = a.DefaultBinary()
	}

	bundledPy := strataBundledPython(runtimeDir)
	strataPy := filepath.Join(runtimeDir, "strata.py")
	hasStrataPy := false
	if runtimeDir != "" {
		if info, err := os.Stat(strataPy); err == nil && !info.IsDir() {
			hasStrataPy = true
		}
	}
	bridgePy := filepath.Join(runtimeDir, StrataForegroundBridgeFile)
	hasBridgePy := false
	if runtimeDir != "" {
		if info, err := os.Stat(bridgePy); err == nil && !info.IsDir() {
			hasBridgePy = true
		}
	}

	profilePath := extractArgString(rc.Args, "profile", "--profile", "config", "--config")
	resolvedModel := resolveStrataModelPath(app, rc.Model)
	familyArg := extractArgString(rc.Args, "family", "--family")
	modelArg := extractArgString(rc.Args, "model", "--model")

	// Direct foreground `serve` mode when user supplies a Strata JSON profile/config without a model path.
	useDirectServe := profilePath != "" && resolvedModel == "" && familyArg == "" && modelArg == ""

	exePath := binary
	var args []string
	var warnings []string

	if bundledPy != "" && hasStrataPy {
		exePath = bundledPy
		if useDirectServe {
			args = append(args, "-u", strataPy, "serve")
		} else if hasBridgePy {
			args = append(args, "-u", bridgePy)
		} else {
			// Fallback for manually installed Strata control trees lacking lw_strata_foreground.py.
			args = append(args, "-u", "-c", StrataForegroundBridgeScript)
		}
	} else {
		if runtimeDir != "" && !filepath.IsAbs(binary) {
			direct := filepath.Join(runtimeDir, binary)
			nested := filepath.Join(runtimeDir, "bin", binary)
			if info, err := os.Stat(direct); err == nil && !info.IsDir() {
				exePath = direct
			} else if info, err := os.Stat(nested); err == nil && !info.IsDir() {
				exePath = nested
			} else {
				exePath = direct
			}
		}
		if useDirectServe {
			args = append(args, "serve")
		} else {
			args = append(args, "launch", "--no-tui", "--yes")
		}
	}

	launchErrors := validateRuntimeAndBinary(runtimeDir, exePath)

	env := copyEnvMap(rc.Env)
	if bundledPy != "" {
		if _, ok := env["PYTHONNOUSERSITE"]; !ok {
			env["PYTHONNOUSERSITE"] = "1"
		}
		if _, ok := env["PYTHONUTF8"]; !ok {
			env["PYTHONUTF8"] = "1"
		}
		if _, ok := env["PYTHONUNBUFFERED"]; !ok {
			env["PYTHONUNBUFFERED"] = "1"
		}
	}

	// Keep Strata's downloaded native engine cache scoped next to LlamaWatcher's strata runtimes dir
	// unless the user explicitly configured STRATA_DATA_DIR or args.data-dir.
	if _, hasEnvData := env["STRATA_DATA_DIR"]; !hasEnvData && extractArgString(rc.Args, "data-dir", "--data-dir") == "" && runtimeDir != "" {
		dataRoot := filepath.Join(filepath.Dir(filepath.Clean(runtimeDir)), ".strata-data")
		env["STRATA_DATA_DIR"] = dataRoot
	}

	if useDirectServe {
		if rc.Host != "" {
			args = append(args, "--host", rc.Host)
		}
		if rc.Port > 0 {
			args = append(args, "--port", fmt.Sprintf("%d", rc.Port))
		}
		if !statMaybeRelative(profilePath, runtimeDir) {
			warnings = append(warnings, fmt.Sprintf("strata profile/config file not found on disk: %s", profilePath))
		}
		args = appendMapArgs(args, rc.Args, rc.ExtraArgs)
	} else {
		if resolvedModel != "" {
			args = append(args, "--model-path", resolvedModel)
			lowModel := strings.ToLower(resolvedModel)
			if strings.HasSuffix(lowModel, ".basalt") {
				warnings = append(warnings, "Strata does not run .basalt packs directly; use a .strata/.gguf model or switch engine to Basalt")
			}
			if _, err := os.Stat(resolvedModel); err != nil {
				warnings = append(warnings, fmt.Sprintf("model path not found on disk: %s", resolvedModel))
			}
		} else if familyArg == "" && modelArg == "" {
			launchErrors = append(launchErrors, "model path (.gguf / .strata / folder), args.config (strata JSON), or args.family + args.model is required")
		}

		// Map top-level host & port into Strata launch + foreground bind flags.
		hasAccess := extractArgString(rc.Args, "access", "--access") != ""
		hasListen := extractArgString(rc.Args, "listen", "--listen") != ""
		hasAPIKey := extractArgString(rc.Args, "api-key", "--api-key", "api-key-env", "--api-key-env") != ""
		_, hasNoKey := rc.Args["no-api-key"]
		_, hasNoKeyDash := rc.Args["--no-api-key"]

		hostTrim := strings.TrimSpace(rc.Host)
		if hostTrim != "" {
			if bundledPy != "" && hasStrataPy {
				args = append(args, "--lw-host", hostTrim)
			}
			if !hasAccess {
				switch hostTrim {
				case "127.0.0.1", "localhost", "::1":
					args = append(args, "--access", "local")
				case "0.0.0.0", "::":
					args = append(args, "--access", "lan")
					if !hasAPIKey && !hasNoKey && !hasNoKeyDash {
						args = append(args, "--no-api-key")
					}
				default:
					args = append(args, "--access", "address")
					if !hasListen {
						args = append(args, "--listen", hostTrim)
					}
					if !hasAPIKey && !hasNoKey && !hasNoKeyDash {
						args = append(args, "--no-api-key")
					}
				}
			}
		}
		if rc.Port > 0 && extractArgString(rc.Args, "port", "--port") == "" {
			args = append(args, "--port", fmt.Sprintf("%d", rc.Port))
		}
		if dataDir := env["STRATA_DATA_DIR"]; dataDir != "" && extractArgString(rc.Args, "data-dir", "--data-dir") == "" {
			args = append(args, "--data-dir", dataDir)
		}
		args = appendMapArgs(args, rc.Args, rc.ExtraArgs)
	}

	if strings.TrimSpace(rc.MMProj) != "" {
		warnings = append(warnings, "Strata manages vision sidecars via args.vision (on|off|gpu|cpu); top-level mmproj is ignored")
	}

	endpointURL, healthURL := buildEndpointAndHealth(app, rc, "/health")

	return CommandPreview{
		Engine:       EngineStrata,
		ExePath:      exePath,
		WorkingDir:   runtimeDir,
		Args:         args,
		CommandLine:  formatCommandLine(exePath, args),
		Env:          env,
		HealthURL:    healthURL,
		EndpointURL:  endpointURL,
		Warnings:     warnings,
		LaunchErrors: launchErrors,
	}
}

func (a *strataAdapter) LoadSchema(exePath string) *RuntimeSchema {
	resolved, info, err := resolveExecutableStat(exePath)
	if err != nil {
		return &RuntimeSchema{
			Engine:     EngineStrata,
			Executable: resolved,
			Available:  false,
			Error:      err.Error(),
			EnumDocs:   strataEnumDocs(),
		}
	}

	mtime := info.ModTime().UnixNano()
	size := info.Size()
	if cached, ok := getCachedSchema(EngineStrata, resolved, size, mtime); ok {
		return cached
	}

	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Second)
	defer cancel()

	// If exePath is bundled python.exe, invoke strata.py beside its parent dir.
	strataScript := findStrataScriptForExecutable(resolved)
	var verOut, serveHelp, launchHelp string
	if strataScript != "" {
		verOut = runHiddenOutput(ctx, resolved, strataScript, "--version")
		serveHelp = runHiddenOutput(ctx, resolved, strataScript, "serve", "--help")
		launchHelp = runHiddenOutput(ctx, resolved, strataScript, "launch", "--help")
	} else {
		verOut = runHiddenOutput(ctx, resolved, "--version")
		serveHelp = runHiddenOutput(ctx, resolved, "serve", "--help")
		launchHelp = runHiddenOutput(ctx, resolved, "launch", "--help")
	}

	if strings.TrimSpace(serveHelp) == "" && strings.TrimSpace(launchHelp) == "" {
		return &RuntimeSchema{
			Engine:     EngineStrata,
			Executable: resolved,
			Version:    firstNonEmptyLine(verOut),
			Available:  false,
			Error:      "strata serve --help and launch --help produced empty output",
			EnumDocs:   strataEnumDocs(),
		}
	}

	schema := ParseStrataSchema(serveHelp, launchHelp, verOut)
	schema.Engine = EngineStrata
	schema.Executable = resolved
	schema.Available = true

	putCachedSchema(EngineStrata, resolved, size, mtime, schema)
	return schema
}

func findStrataScriptForExecutable(exePath string) string {
	low := strings.ToLower(filepath.Base(exePath))
	if !strings.HasPrefix(low, "python") {
		return ""
	}
	dir := filepath.Dir(exePath)
	for _, cand := range []string{
		filepath.Join(filepath.Dir(dir), "strata.py"),
		filepath.Join(filepath.Dir(filepath.Dir(dir)), "strata.py"),
		filepath.Join(dir, "strata.py"),
	} {
		if info, err := os.Stat(cand); err == nil && !info.IsDir() {
			return cand
		}
	}
	return ""
}

// ParseStrataSchema merges `strata serve --help`, `strata launch --help`, and `--version` with curated Strata docs.
func ParseStrataSchema(serveHelpText, launchHelpText, versionText string) *RuntimeSchema {
	enumDocs := strataEnumDocs()
	curated := strataCuratedFlagDocs()
	schema := &RuntimeSchema{
		Engine:   EngineStrata,
		Version:  firstNonEmptyLine(versionText),
		Flags:    map[string]*FlagDoc{},
		Aliases:  map[string]string{},
		EnumDocs: enumDocs,
	}

	addOrMerge := func(doc FlagDoc) {
		if doc.Flag == "" {
			return
		}
		if enums, ok := enumDocs[doc.Flag]; ok {
			doc.EnumValues = enums
		}
		if c, ok := curated[doc.Flag]; ok {
			if strings.TrimSpace(doc.Description) == "" {
				doc.Description = c.Description
			}
			if strings.TrimSpace(doc.ValueHint) == "" {
				doc.ValueHint = c.ValueHint
			}
			if strings.TrimSpace(doc.Section) == "" {
				doc.Section = c.Section
			}
		}
		existing, exists := schema.Flags[doc.Flag]
		if !exists {
			cp := doc
			schema.Flags[doc.Flag] = &cp
		} else {
			if strings.TrimSpace(existing.Description) == "" && strings.TrimSpace(doc.Description) != "" {
				existing.Description = doc.Description
			}
			if strings.TrimSpace(existing.ValueHint) == "" && strings.TrimSpace(doc.ValueHint) != "" {
				existing.ValueHint = doc.ValueHint
			}
			if len(existing.EnumValues) == 0 && len(doc.EnumValues) > 0 {
				existing.EnumValues = doc.EnumValues
			}
			seen := make(map[string]bool, len(existing.Aliases))
			for _, al := range existing.Aliases {
				seen[al] = true
			}
			for _, al := range doc.Aliases {
				if al != "" && al != existing.Flag && !seen[al] {
					existing.Aliases = append(existing.Aliases, al)
					seen[al] = true
				}
			}
		}
		schema.Aliases[doc.Flag] = doc.Flag
		for _, al := range schema.Flags[doc.Flag].Aliases {
			schema.Aliases[al] = doc.Flag
		}
	}

	for _, doc := range parseBasaltServeHelp(serveHelpText) {
		addOrMerge(doc)
	}
	for _, doc := range parseBasaltServeHelp(launchHelpText) {
		addOrMerge(doc)
	}
	for _, doc := range curated {
		addOrMerge(doc)
	}

	keys := make([]string, 0, len(schema.Flags))
	for k := range schema.Flags {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	schema.FlagList = make([]FlagDoc, 0, len(keys))
	for _, k := range keys {
		schema.FlagList = append(schema.FlagList, *schema.Flags[k])
	}
	return schema
}

var strataShortAliases = map[string]string{
	"c": "config",
}

func (a *strataAdapter) ValidateArgs(rc RunConfig, schema *RuntimeSchema) []string {
	return validateArgsAgainstSchemaWithMap(rc, schema, strataShortAliases, "Strata launch/serve --help")
}

func strataCuratedFlagDocs() map[string]FlagDoc {
	return map[string]FlagDoc{
		"context": {
			Flag:        "context",
			ValueHint:   "SIZE",
			Section:     "Context",
			Description: "Context window size (e.g. 32k, 64k, 128k, 256k, or exact token count like 65536).",
		},
		"kv": {
			Flag:        "kv",
			ValueHint:   "FORMAT",
			Section:     "Memory & Cache",
			Description: "KV cache precision/format (e.g. int8, fp8, q8_0, q4_0) to trade VRAM for longer context.",
		},
		"parallel": {
			Flag:        "parallel",
			ValueHint:   "N",
			Section:     "Concurrency",
			Description: "Number of simultaneous serving slots (default 1 for single-task baseline).",
		},
		"gpu": {
			Flag:        "gpu",
			ValueHint:   "LIST",
			Section:     "Hardware",
			Description: "Target GPU index or comma-separated list (e.g. 0 or 0,1).",
		},
		"vision": {
			Flag:        "vision",
			ValueHint:   "MODE",
			Section:     "Multimodal",
			Description: "Control built-in vision reader sidecar placement (off, on, gpu, cpu).",
		},
		"vram-budget-gib": {
			Flag:        "vram-budget-gib",
			ValueHint:   "GIB",
			Section:     "Memory & Cache",
			Description: "Maximum VRAM budget in GiB for Strata's tiered VRAM/RAM expert placement.",
		},
		"ram-budget-gib": {
			Flag:        "ram-budget-gib",
			ValueHint:   "GIB",
			Section:     "Memory & Cache",
			Description: "Maximum system RAM budget in GiB for overflow MoE experts.",
		},
		"vram-reserve-mib": {
			Flag:        "vram-reserve-mib",
			ValueHint:   "MIB",
			Section:     "Memory & Cache",
			Description: "Target MiB of VRAM to leave free for the OS desktop and other applications.",
		},
		"expert-vram": {
			Flag:        "expert-vram",
			ValueHint:   "GIB",
			Section:     "MoE",
			Description: "Hot-expert VRAM cache pool size in GiB for tiered MoE streaming.",
		},
		"drafting": {
			Flag:        "drafting",
			ValueHint:   "MODE",
			Section:     "Speculative Decoding",
			Description: "Speculative drafting engine selection (auto, mtp, dflash2, dfly, off).",
		},
		"mtp": {
			Flag:        "mtp",
			ValueHint:   "MODE",
			Section:     "Speculative Decoding",
			Description: "Enable or disable built-in Multi-Token Prediction draft layer (auto, on, off).",
		},
		"tune": {
			Flag:        "tune",
			ValueHint:   "MODE",
			Section:     "Startup",
			Description: "Launch calibration mode (skip for immediate startup, quick, or thorough).",
		},
		"set": {
			Flag:        "set",
			ValueHint:   "KEY=VALUE",
			Section:     "Advanced",
			Description: "Pass an advanced engine setting or STRATA_* variable (repeatable list, e.g. prefill=65536).",
		},
		"config": {
			Flag:        "config",
			Aliases:     []string{"profile"},
			ValueHint:   "CONFIG.json",
			Section:     "Profile",
			Description: "Existing Strata JSON run config (strata-<model>.json) for direct foreground `strata serve`.",
		},
		"family": {
			Flag:        "family",
			ValueHint:   "FAMILY",
			Section:     "Model",
			Description: "Strata model family selector (e.g. qwen4-35b-a3b, qwen, unsloth, dsv41, glimmer).",
		},
		"api-key": {
			Flag:        "api-key",
			ValueHint:   "KEY",
			Section:     "Security",
			Description: "Bearer API key required by clients (recommended: ${secret:engine_api_key}; also disables DNS-rebinding host checks).",
		},
	}
}

func strataEnumDocs() map[string]map[string]string {
	return map[string]map[string]string{
		"context": {
			"32k":  "32K token context window (tight floor / higher-intelligence alternate).",
			"64k":  "64K token context window (recommended baseline for pi / opencode task chains).",
			"128k": "128K token context window (long multi-file coding sessions).",
			"256k": "256K token context window (workstation / 32 GB+ VRAM setups).",
		},
		"vision": {
			"off": "Disable vision sidecar to keep maximum VRAM/RAM headroom for text & context.",
			"on":  "Enable vision sidecar using Strata's automatic CPU/GPU placement rule.",
			"cpu": "Pin the vision reader to CPU RAM to preserve VRAM on <=16 GB GPUs.",
			"gpu": "Keep the vision reader in GPU VRAM for lowest image latency.",
		},
		"tune": {
			"skip":     "Skip interactive auto-tuning and start serving immediately (recommended for LlamaWatcher configs).",
			"quick":    "Run Strata's quick hardware sweep (~20 min) before serving.",
			"thorough": "Run Strata's thorough sweep (up to 2 hours).",
		},
		"drafting": {
			"auto":    "Use the best supported drafter (MTP / DFlash2) for the loaded model.",
			"mtp":     "Use built-in Multi-Token Prediction drafting.",
			"dflash2": "Use DFlash2 external drafter sidecar.",
			"off":     "Disable speculative drafting to save ~1 GB VRAM.",
		},
		"kv": {
			"int8": "8-bit quantized KV cache (high quality, ~50% VRAM savings).",
			"fp8":  "FP8 quantized KV cache where supported by hardware.",
			"q8_0": "8-bit quantized KV cache.",
			"q4_0": "4-bit quantized KV cache (maximum context density, check tool-calling quality).",
		},
	}
}

func (a *strataAdapter) ListTemplates() []ConfigTemplate {
	return []ConfigTemplate{
		{
			ID:          "strata-moe",
			Engine:      EngineStrata,
			Name:        "Strata MoE (Tiered VRAM+RAM)",
			Family:      "Strata MoE",
			Description: "Cross-vendor tiered MoE starter with hot-expert VRAM caching, 64K context, and single-slot baseline.",
			DefaultName: "Strata MoE Starter",
			SuggestedID: "strata-moe-starter",
		},
		{
			ID:          "strata-qwen4",
			Engine:      EngineStrata,
			Name:        "Strata Qwen4-35B-A3B",
			Family:      "Qwen",
			Description: "Strata starter tuned for Qwen4-35B-A3B (.gguf or .strata) with 64K context and desktop VRAM reserve.",
			DefaultName: "Strata Qwen4-35B-A3B",
			SuggestedID: "strata-qwen4-35b-a3b",
		},
		{
			ID:          "strata-profile",
			Engine:      EngineStrata,
			Name:        "Strata Saved JSON Profile",
			Family:      "Strata Profile",
			Description: "Direct foreground `strata serve --config` wrapper for an existing strata-<model>.json profile.",
			DefaultName: "Strata Profile",
			SuggestedID: "strata-profile",
		},
	}
}

func (a *strataAdapter) RenderTemplateYAML(templateID, displayName, modelsDir string) (string, error) {
	want := strings.ToLower(strings.TrimSpace(templateID))
	if want == "" {
		want = "strata-moe"
	}
	var tpl ConfigTemplate
	found := false
	for _, cand := range a.ListTemplates() {
		if cand.ID == want {
			tpl = cand
			found = true
			break
		}
	}
	if !found {
		return "", fmt.Errorf("unknown strata template %q", templateID)
	}
	name := strings.TrimSpace(displayName)
	if name == "" {
		name = tpl.DefaultName
	}

	nameScalar, err := formatYAMLScalar(name)
	if err != nil {
		return "", err
	}

	var b strings.Builder
	fmt.Fprintf(&b, "# Starter template: %s (%s)\n", tpl.Name, tpl.Family)
	fmt.Fprintf(&b, "engine: %s\n", EngineStrata)
	fmt.Fprintf(&b, "name: %s\n", nameScalar)
	b.WriteString("description: \"\"\n")
	b.WriteString("host: 127.0.0.1\n")
	b.WriteString("port: 8080\n")

	switch tpl.ID {
	case "strata-profile":
		b.WriteString("priority: normal\n")
		b.WriteString("env:\n")
		b.WriteString("  # STRATA_ALLOWED_HOSTS: \"my-host\"  # Needed if proxied by hostname without an api-key\n")
		b.WriteString("\nargs:\n")
		b.WriteString("  config: strata-model.json\n")
		b.WriteString("  # parallel: 2\n")
		b.WriteString("  # api-key: ${secret:engine_api_key}\n")
	case "strata-qwen4":
		modelPlaceholder := filepath.Join("models", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
		if strings.TrimSpace(modelsDir) != "" {
			modelPlaceholder = filepath.Join(strings.TrimSpace(modelsDir), "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
		}
		modelScalar, _ := formatYAMLScalar(modelPlaceholder)
		fmt.Fprintf(&b, "model: %s\n", modelScalar)
		b.WriteString("priority: normal\n")
		b.WriteString("env:\n")
		b.WriteString("  CUDA_DEVICE_ORDER: \"PCI_BUS_ID\"\n")
		b.WriteString("  # CUDA_VISIBLE_DEVICES: \"0\"\n")
		b.WriteString("\nargs:\n")
		b.WriteString("  context: 64k\n")
		b.WriteString("  # parallel: 2\n")
		b.WriteString("  vision: off\n")
		b.WriteString("  tune: skip\n")
		b.WriteString("  gpu: 0\n")
		b.WriteString("  vram-reserve-mib: 2048\n")
		b.WriteString("  # api-key: ${secret:engine_api_key}\n")
	default: // strata-moe
		modelPlaceholder := filepath.Join("models", "your-moe-model.gguf")
		if strings.TrimSpace(modelsDir) != "" {
			modelPlaceholder = filepath.Join(strings.TrimSpace(modelsDir), "your-moe-model.gguf")
		}
		modelScalar, _ := formatYAMLScalar(modelPlaceholder)
		fmt.Fprintf(&b, "model: %s\n", modelScalar)
		b.WriteString("priority: normal\n")
		b.WriteString("env:\n")
		b.WriteString("  CUDA_DEVICE_ORDER: \"PCI_BUS_ID\"\n")
		b.WriteString("  # STRATA_ALLOWED_HOSTS: \"my-host\"\n")
		b.WriteString("\nargs:\n")
		b.WriteString("  context: 64k\n")
		b.WriteString("  # parallel: 2\n")
		b.WriteString("  vision: off\n")
		b.WriteString("  tune: skip\n")
		b.WriteString("  vram-reserve-mib: 2048\n")
		b.WriteString("  # gpu: 0\n")
		b.WriteString("  # vram-budget-gib: 14\n")
		b.WriteString("  # ram-budget-gib: 48\n")
		b.WriteString("  # api-key: ${secret:engine_api_key}\n")
	}
	return b.String(), nil
}

func (a *strataAdapter) MatchesCommand(tokens []string, exeTok string) bool {
	if exeTok != "" {
		base := strings.ToLower(filepath.Base(strings.ReplaceAll(exeTok, `\`, string(filepath.Separator))))
		if strings.Contains(base, "strata") {
			return true
		}
	}
	hasSubcmd := false
	hasStrataFlag := false
	for i, tok := range tokens {
		low := strings.ToLower(tok)
		if strings.HasSuffix(low, ".strata") || strings.Contains(low, "strata.py") || strings.Contains(low, "strata-") && strings.HasSuffix(low, ".json") {
			return true
		}
		if i <= 2 && (low == "launch" || low == "serve") {
			hasSubcmd = true
		}
		switch {
		case strings.HasPrefix(low, "--vram-budget-gib"),
			strings.HasPrefix(low, "--ram-budget-gib"),
			strings.HasPrefix(low, "--expert-vram"),
			strings.HasPrefix(low, "--vram-reserve-mib"),
			strings.HasPrefix(low, "--model-path"),
			strings.HasPrefix(low, "--no-tui"),
			strings.HasPrefix(low, "--drafting"):
			hasStrataFlag = true
		}
	}
	return hasSubcmd && hasStrataFlag
}

func (a *strataAdapter) ImportCommand(tokens []string, env map[string]string, _ DefaultsConfig, preWarnings []string) (ImportResult, error) {
	if len(tokens) == 0 {
		return ImportResult{}, fmt.Errorf("no strata executable or flags found after environment assignments")
	}

	rc := RunConfig{
		Engine:   EngineStrata,
		Host:     "127.0.0.1",
		Port:     8080,
		Priority: "normal",
		Env:      copyEnvMap(env),
		Args:     map[string]any{},
	}
	warnings := append([]string{}, preWarnings...)

	idx := 0
	// Consume executable (and optional strata.py script token if invoked via python).
	if idx < len(tokens) && !strings.HasPrefix(tokens[idx], "-") {
		first := tokens[idx]
		lowFirst := strings.ToLower(filepath.Base(strings.ReplaceAll(first, `\`, string(filepath.Separator))))
		if lowFirst == "launch" || lowFirst == "serve" {
			idx++
		} else {
			idx++
			dir := extractDirPreservingStyle(first)
			if strings.HasPrefix(lowFirst, "python") && idx < len(tokens) && strings.HasSuffix(strings.ToLower(tokens[idx]), ".py") {
				scriptDir := extractDirPreservingStyle(tokens[idx])
				if scriptDir != "" && scriptDir != "." {
					rc.RuntimeDir = scriptDir
				}
				idx++
			} else {
				if dir != "" && dir != "." {
					rc.RuntimeDir = dir
				}
				if lowFirst != "" && lowFirst != "." {
					rc.Binary = filepath.Base(strings.ReplaceAll(first, `\`, string(filepath.Separator)))
				}
			}
		}
	}
	if idx < len(tokens) && (strings.EqualFold(tokens[idx], "launch") || strings.EqualFold(tokens[idx], "serve")) {
		idx++
	}

	for idx < len(tokens) {
		tok := tokens[idx]
		if tok == ";" {
			idx++
			continue
		}
		if !strings.HasPrefix(tok, "-") || tok == "-" {
			rc.ExtraArgs = append(rc.ExtraArgs, tok)
			warnings = append(warnings, fmt.Sprintf("unexpected positional token %q placed in extra_args", tok))
			idx++
			continue
		}

		key, inlineVal, hasEq := splitFlagToken(tok)
		canonical := strings.TrimSpace(key)
		var val string
		hasVal := false
		if hasEq {
			val = inlineVal
			hasVal = true
		} else if idx+1 < len(tokens) && !looksLikeFlag(tokens[idx+1]) && tokens[idx+1] != ";" {
			val = tokens[idx+1]
			hasVal = true
			idx++
		}
		idx++

		switch canonical {
		case "no-tui", "yes", "open", "restart":
			// Handled automatically by LlamaWatcher's foreground launcher.
			continue
		case "host", "listen":
			if hasVal && strings.TrimSpace(val) != "" {
				rc.Host = val
			}
		case "access":
			if hasVal {
				switch strings.ToLower(strings.TrimSpace(val)) {
				case "local":
					rc.Host = "127.0.0.1"
				case "lan":
					rc.Host = "0.0.0.0"
				default:
					appendRunConfigArg(rc.Args, canonical, val)
				}
			}
		case "port":
			if !hasVal {
				warnings = append(warnings, "--port was passed without a value; keeping 8080")
				continue
			}
			p, perr := strconv.Atoi(val)
			if perr != nil || p < 1 || p > 65535 {
				warnings = append(warnings, fmt.Sprintf("invalid --port %q; keeping default %d", val, rc.Port))
				continue
			}
			rc.Port = p
		case "model-path":
			if hasVal && strings.TrimSpace(val) != "" {
				rc.Model = val
			}
		default:
			if canonical == "" {
				continue
			}
			var typed any = true
			if hasVal {
				typed = parseFlagScalar(canonical, val)
			}
			appendRunConfigArg(rc.Args, canonical, typed)
		}
	}

	if rc.Model == "" && extractArgString(rc.Args, "config", "profile", "family", "model") == "" {
		warnings = append(warnings, "no --model-path, --config/--profile, or --model found; set model or args.config before starting")
	}

	rc.Name = deriveStrataImportedName(rc)
	suggestedID := SlugifyID(rc.Name)

	rawYAML, err := marshalImportedYAML(rc, "# Imported from strata CLI command")
	if err != nil {
		return ImportResult{}, err
	}
	rc.RawYAML = rawYAML
	if len(rc.Env) == 0 {
		rc.Env = nil
	}
	if len(rc.Args) == 0 {
		rc.Args = nil
	}
	return ImportResult{
		Config:      rc,
		RawYAML:     rawYAML,
		SuggestedID: suggestedID,
		Warnings:    warnings,
	}, nil
}

func deriveStrataImportedName(rc RunConfig) string {
	if strings.TrimSpace(rc.Model) != "" {
		base := rc.Model
		if idx := strings.LastIndexAny(base, `/\`); idx >= 0 {
			base = base[idx+1:]
		}
		for _, ext := range []string{".strata", ".STRATA", ".gguf", ".GGUF"} {
			base = strings.TrimSuffix(base, ext)
		}
		if base != "" {
			return "Strata " + base
		}
	}
	if fam := extractArgString(rc.Args, "family"); fam != "" {
		if m := extractArgString(rc.Args, "model"); m != "" {
			return fmt.Sprintf("Strata %s %s", fam, m)
		}
		return "Strata " + fam
	}
	if cfg := extractArgString(rc.Args, "config", "profile"); cfg != "" {
		base := filepath.Base(strings.ReplaceAll(cfg, `\`, string(filepath.Separator)))
		base = strings.TrimSuffix(base, filepath.Ext(base))
		if base != "" {
			return base
		}
	}
	return "Strata Model"
}

func parseContextTokenSpec(raw string) int {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return 0
	}
	if strings.HasSuffix(s, "k") {
		numStr := strings.TrimSuffix(s, "k")
		if n, err := strconv.Atoi(numStr); err == nil && n > 0 {
			return n * 1024
		}
	}
	if strings.HasSuffix(s, "m") {
		numStr := strings.TrimSuffix(s, "m")
		if n, err := strconv.Atoi(numStr); err == nil && n > 0 {
			return n * 1024 * 1024
		}
	}
	if n, err := strconv.Atoi(s); err == nil && n > 0 {
		return n
	}
	return 0
}

func (a *strataAdapter) ExtractContextSize(rc RunConfig) int {
	ctxSize := 65536
	for _, key := range []string{"context", "--context", "max-context", "--max-context"} {
		if v, ok := rc.Args[key]; ok {
			if n := parseContextTokenSpec(fmt.Sprint(v)); n > 0 {
				ctxSize = n
				break
			}
		}
	}
	for _, key := range []string{"parallel", "--parallel"} {
		if v, ok := rc.Args[key]; ok {
			if p, err := strconv.Atoi(fmt.Sprint(v)); err == nil && p > 1 {
				return ctxSize / p
			}
		}
	}
	return ctxSize
}

func (a *strataAdapter) PreflightWarnings(rc RunConfig, _ []string) []string {
	var warnings []string
	host := strings.TrimSpace(rc.Host)
	if host != "" && host != "127.0.0.1" && host != "localhost" && host != "::1" {
		hasKey := extractArgString(rc.Args, "api-key", "--api-key", "api-key-env", "--api-key-env") != ""
		hasAllowed := strings.TrimSpace(rc.Env["STRATA_ALLOWED_HOSTS"]) != ""
		if !hasKey && !hasAllowed {
			warnings = append(warnings, "Strata enforces DNS-rebinding Host checks for hostname access unless args.api-key (${secret:engine_api_key}) or env.STRATA_ALLOWED_HOSTS is set")
		}
	}
	return warnings
}
