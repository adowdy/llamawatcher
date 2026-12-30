package config

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
)

const (
	EngineLlamaCpp = "llama.cpp"
	EngineDefault  = EngineLlamaCpp
)

// EngineDefaults describes default runtime paths and connection settings for an engine.
type EngineDefaults struct {
	RuntimeDir string `json:"runtime_dir"`
	Binary     string `json:"binary"`
	HealthPath string `json:"health_path"`
	Host       string `json:"host"`
	Port       int    `json:"port"`
}

// EngineInfo describes metadata and capabilities for a registered inference engine.
type EngineInfo struct {
	ID                string         `json:"id"`
	Name              string         `json:"name"`
	ShortName         string         `json:"short_name"`
	Description       string         `json:"description"`
	ModelExtensions   []string       `json:"model_extensions"`
	HardwareNote      string         `json:"hardware_note,omitempty"`
	IsDefault         bool           `json:"is_default"`
	SupportsMMProj    bool           `json:"supports_mmproj"`
	DefaultTemplateID string         `json:"default_template_id"`
	Defaults          EngineDefaults `json:"defaults"`
}

// EngineAdapter defines the contract every pluggable inference backend implements.
type EngineAdapter interface {
	Info() EngineInfo
	DefaultBinary() string
	ResolveRuntimeDir(app AppConfig, rc RunConfig) string
	BuildCommand(app AppConfig, rc RunConfig) CommandPreview
	LoadSchema(exePath string) *RuntimeSchema
	ValidateArgs(rc RunConfig, schema *RuntimeSchema) []string
	ListTemplates() []ConfigTemplate
	RenderTemplateYAML(templateID, displayName, modelsDir string) (string, error)
	MatchesCommand(tokens []string, exeTok string) bool
	ImportCommand(tokens []string, env map[string]string, defaults DefaultsConfig, preWarnings []string) (ImportResult, error)
	ExtractContextSize(rc RunConfig) int
	PreflightWarnings(rc RunConfig, gpuNames []string) []string
}

var (
	engineRegistryMu sync.RWMutex
	engineRegistry   = map[string]EngineAdapter{}
	engineOrder      []string
)

// NormalizeEngine canonicalizes engine identifiers and maps empty/aliases to EngineDefault.
func NormalizeEngine(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	switch s {
	case "", "llamacpp", "llama-cpp", "llama_cpp", "llama.cpp", "llama-server":
		return EngineLlamaCpp
	case "basalt", "basalt-server", "basalt.exe":
		return EngineBasalt
	case "strata", "strata-server", "strata.exe", "strata.cmd", "strata.py":
		return EngineStrata
	default:
		return s
	}
}

// RegisterEngine registers or replaces an EngineAdapter while keeping EngineDefault first.
func RegisterEngine(adapter EngineAdapter) {
	if adapter == nil {
		return
	}
	id := NormalizeEngine(adapter.Info().ID)
	engineRegistryMu.Lock()
	defer engineRegistryMu.Unlock()
	if _, exists := engineRegistry[id]; !exists {
		if id == EngineDefault {
			engineOrder = append([]string{id}, engineOrder...)
		} else {
			engineOrder = append(engineOrder, id)
		}
	}
	engineRegistry[id] = adapter
}

// ResolveEngine returns the registered adapter for id (defaulting empty to llama.cpp).
func ResolveEngine(id string) (EngineAdapter, error) {
	norm := NormalizeEngine(id)
	engineRegistryMu.RLock()
	adapter, ok := engineRegistry[norm]
	engineRegistryMu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("unknown engine %q", id)
	}
	return adapter, nil
}

// ListEngines returns registered engine metadata in registration order with llama.cpp first.
func ListEngines() []EngineInfo {
	adapters := AllEngineAdapters()
	out := make([]EngineInfo, 0, len(adapters))
	for _, a := range adapters {
		out = append(out, a.Info())
	}
	return out
}

// AllEngineAdapters returns all registered adapters in registration order with llama.cpp first.
func AllEngineAdapters() []EngineAdapter {
	engineRegistryMu.RLock()
	defer engineRegistryMu.RUnlock()
	out := make([]EngineAdapter, 0, len(engineOrder))
	for _, id := range engineOrder {
		if a, ok := engineRegistry[id]; ok {
			out = append(out, a)
		}
	}
	return out
}

func appendMapArgs(args []string, argMap map[string]any, extraArgs []string) []string {
	keys := make([]string, 0, len(argMap))
	for k := range argMap {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	for _, k := range keys {
		flag := k
		if !strings.HasPrefix(flag, "-") {
			flag = "--" + flag
		}
		val := argMap[k]
		switch typed := val.(type) {
		case nil:
			continue
		case bool:
			if typed {
				args = append(args, flag)
			}
		case []any:
			for _, item := range typed {
				if item == nil {
					continue
				}
				args = append(args, flag, fmt.Sprint(item))
			}
		case []string:
			for _, item := range typed {
				args = append(args, flag, item)
			}
		default:
			args = append(args, flag, fmt.Sprint(typed))
		}
	}

	for _, extra := range extraArgs {
		if strings.TrimSpace(extra) != "" {
			args = append(args, extra)
		}
	}
	return args
}

func buildEndpointAndHealth(app AppConfig, rc RunConfig, defaultHealthPath string) (string, string) {
	healthPath := strings.TrimSpace(rc.HealthPath)
	if healthPath == "" {
		healthPath = strings.TrimSpace(app.Defaults.HealthPath)
	}
	if healthPath == "" {
		healthPath = defaultHealthPath
	}
	if healthPath == "" {
		healthPath = "/health"
	}
	if !strings.HasPrefix(healthPath, "/") {
		healthPath = "/" + healthPath
	}

	connectHost := rc.Host
	if connectHost == "" || connectHost == "0.0.0.0" || connectHost == "::" {
		connectHost = "127.0.0.1"
	}
	endpointURL := fmt.Sprintf("http://%s:%d", connectHost, rc.Port)
	healthURL := endpointURL + healthPath
	return endpointURL, healthURL
}

func copyEnvMap(src map[string]string) map[string]string {
	env := make(map[string]string, len(src))
	for k, v := range src {
		env[k] = v
	}
	return env
}

func validateRuntimeAndBinary(runtimeDir, exePath string) []string {
	var launchErrors []string
	if runtimeDir == "" {
		launchErrors = append(launchErrors, "runtime_dir is empty")
	} else if info, err := os.Stat(runtimeDir); err != nil || !info.IsDir() {
		launchErrors = append(launchErrors, fmt.Sprintf("runtime_dir not found: %s", runtimeDir))
	}
	if info, err := os.Stat(exePath); err != nil || info.IsDir() {
		launchErrors = append(launchErrors, fmt.Sprintf("binary not found: %s", exePath))
	}
	return launchErrors
}
