package config

import (
	"bytes"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

var validIDPattern = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]*$`)

// AppConfig holds global defaults loaded from configs/_app.yaml.
type AppConfig struct {
	Server   ServerConfig   `yaml:"server" json:"server"`
	Defaults DefaultsConfig `yaml:"defaults" json:"defaults"`
}

type ServerConfig struct {
	Host    string `yaml:"host" json:"host"`
	Port    int    `yaml:"port" json:"port"`
	TLSCert string `yaml:"tls_cert,omitempty" json:"tls_cert,omitempty"`
	TLSKey  string `yaml:"tls_key,omitempty" json:"tls_key,omitempty"`
}

// ResolveTLS merges optional CLI flag overrides over ServerConfig.TLSCert and TLSKey,
// resolves relative paths (against configsDir for _app.yaml values, or CWD for CLI flags),
// and validates that both cert and key are supplied together when enabling HTTPS.
func (s ServerConfig) ResolveTLS(flagCert, flagKey, configsDir string) (certPath, keyPath string, enabled bool, err error) {
	resolvePath := func(flagVal, cfgVal string) string {
		if v := strings.TrimSpace(flagVal); v != "" {
			if abs, absErr := filepath.Abs(v); absErr == nil {
				return abs
			}
			return v
		}
		v := strings.TrimSpace(cfgVal)
		if v == "" {
			return ""
		}
		if !filepath.IsAbs(v) && strings.TrimSpace(configsDir) != "" {
			v = filepath.Join(configsDir, v)
		}
		if abs, absErr := filepath.Abs(v); absErr == nil {
			return abs
		}
		return v
	}

	certPath = resolvePath(flagCert, s.TLSCert)
	keyPath = resolvePath(flagKey, s.TLSKey)
	if certPath == "" && keyPath == "" {
		return "", "", false, nil
	}
	if certPath == "" || keyPath == "" {
		return "", "", false, errors.New("both tls_cert (--tls-cert) and tls_key (--tls-key) must be set together to enable HTTPS")
	}
	return certPath, keyPath, true, nil
}

type DefaultsConfig struct {
	RuntimeDir        string            `yaml:"runtime_dir" json:"runtime_dir"`
	RuntimesDir       string            `yaml:"runtimes_dir,omitempty" json:"runtimes_dir,omitempty"`
	ExtraRuntimesDirs []string          `yaml:"extra_runtimes_dirs,omitempty" json:"extra_runtimes_dirs,omitempty"`
	ModelsDir         string            `yaml:"models_dir,omitempty" json:"models_dir,omitempty"`
	ExtraModelsDirs   []string          `yaml:"extra_models_dirs,omitempty" json:"extra_models_dirs,omitempty"`
	EngineRuntimeDirs map[string]string `yaml:"engine_runtime_dirs,omitempty" json:"engine_runtime_dirs,omitempty"`
	Binary            string            `yaml:"binary" json:"binary"`
	HealthPath        string `yaml:"health_path" json:"health_path"`
	HealthIntervalMs  int    `yaml:"health_interval_ms" json:"health_interval_ms"`
	StartupTimeoutSec int    `yaml:"startup_timeout_sec" json:"startup_timeout_sec"`
	LogLines          int    `yaml:"log_lines" json:"log_lines"`
}

// RunConfig represents one user-editable YAML file in configs/.
type RunConfig struct {
	ID          string            `yaml:"-" json:"id"`
	FileName    string            `yaml:"-" json:"file_name"`
	FilePath    string            `yaml:"-" json:"file_path"`
	RawYAML     string            `yaml:"-" json:"raw_yaml"`
	UpdatedAt   time.Time         `yaml:"-" json:"updated_at,omitempty"`
	Engine      string            `yaml:"engine,omitempty" json:"engine"`
	Name        string            `yaml:"name" json:"name"`
	Description string            `yaml:"description" json:"description"`
	RuntimeDir  string            `yaml:"runtime_dir" json:"runtime_dir"`
	Binary      string            `yaml:"binary" json:"binary"`
	Priority       string            `yaml:"priority" json:"priority"`
	AutoRestart    bool              `yaml:"auto_restart" json:"auto_restart"`
	AllowRemoteRun bool              `yaml:"allow_remote_run,omitempty" json:"allow_remote_run"`
	HealthPath     string            `yaml:"health_path" json:"health_path"`
	Env         map[string]string `yaml:"env" json:"env"`
	Host        string            `yaml:"host" json:"host"`
	Port        int               `yaml:"port" json:"port"`
	Model       string            `yaml:"model" json:"model"`
	MMProj      string            `yaml:"mmproj" json:"mmproj"`
	Args        map[string]any    `yaml:"args" json:"args"`
	ExtraArgs       []string               `yaml:"extra_args" json:"extra_args"`
	PairAlias       string                 `yaml:"pair_alias,omitempty" json:"pair_alias,omitempty"`
	Companion       *CompanionConfig       `yaml:"companion,omitempty" json:"companion,omitempty"`
	SubagentProfile *SubagentProfileConfig `yaml:"subagent_profile,omitempty" json:"subagent_profile,omitempty"`
}

// CommandPreview describes the exact executable, argv, env, and validation status for a RunConfig.
type CommandPreview struct {
	Engine        string            `json:"engine"`
	ExePath       string            `json:"exe_path"`
	WorkingDir    string            `json:"working_dir"`
	Args          []string          `json:"args"`
	CommandLine   string            `json:"command_line"`
	Env           map[string]string `json:"env"`
	HealthURL     string            `json:"health_url"`
	EndpointURL   string            `json:"endpoint_url"`
	Warnings      []string          `json:"warnings"`
	LaunchErrors  []string          `json:"launch_errors"`
	IsPair        bool              `json:"is_pair,omitempty"`
	SharedWeights bool              `json:"shared_weights,omitempty"`
	PairAliases   []string          `json:"pair_aliases,omitempty"`
	Companion     *CommandPreview   `json:"companion,omitempty"`
}

// DefaultBinaryName returns the platform default llama-server binary name.
func DefaultBinaryName() string {
	if runtime.GOOS == "windows" {
		return "llama-server.exe"
	}
	return "llama-server"
}

// DefaultAppConfig returns sensible defaults when _app.yaml is absent or partial.
func DefaultAppConfig() AppConfig {
	defaultRuntime := `C:\llamacpp`
	if runtime.GOOS != "windows" {
		defaultRuntime = "/usr/local/bin"
	}
	return AppConfig{
		Server: ServerConfig{
			Host: "127.0.0.1",
			Port: 7860,
		},
		Defaults: DefaultsConfig{
			RuntimeDir:        defaultRuntime,
			Binary:            DefaultBinaryName(),
			HealthPath:        "/health",
			HealthIntervalMs:  2000,
			StartupTimeoutSec: 180,
			LogLines:          1000,
		},
	}
}

// LoadAppConfig loads configs/_app.yaml if present, falling back to defaults.
func LoadAppConfig(configsDir string) (AppConfig, error) {
	cfg := DefaultAppConfig()
	appPath := filepath.Join(configsDir, "_app.yaml")
	data, err := os.ReadFile(appPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return cfg, nil
		}
		return cfg, fmt.Errorf("read %s: %w", appPath, err)
	}
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return cfg, fmt.Errorf("parse %s: %w", appPath, err)
	}
	if cfg.Server.Host == "" {
		cfg.Server.Host = "127.0.0.1"
	}
	if cfg.Server.Port <= 0 {
		cfg.Server.Port = 7860
	}
	if cfg.Defaults.Binary == "" {
		cfg.Defaults.Binary = DefaultBinaryName()
	}
	if cfg.Defaults.HealthPath == "" {
		cfg.Defaults.HealthPath = "/health"
	}
	if cfg.Defaults.HealthIntervalMs <= 0 {
		cfg.Defaults.HealthIntervalMs = 2000
	}
	if cfg.Defaults.StartupTimeoutSec <= 0 {
		cfg.Defaults.StartupTimeoutSec = 180
	}
	if cfg.Defaults.LogLines <= 0 {
		cfg.Defaults.LogLines = 1000
	}
	return cfg, nil
}

// SaveAppServerHost persists server.host in configs/_app.yaml while preserving
// existing port, TLS paths, defaults, and YAML comments.
func SaveAppServerHost(configsDir, host string) error {
	host = strings.TrimSpace(host)
	if strings.EqualFold(host, "localhost") {
		host = "127.0.0.1"
	}
	if host != "127.0.0.1" && host != "0.0.0.0" && host != "::" && net.ParseIP(host) == nil {
		return fmt.Errorf("invalid dashboard host %q (use 127.0.0.1, 0.0.0.0, ::, or an IP address)", host)
	}
	if err := os.MkdirAll(configsDir, 0o755); err != nil {
		return fmt.Errorf("create configs dir %s: %w", configsDir, err)
	}
	appPath := filepath.Join(configsDir, "_app.yaml")
	data, err := os.ReadFile(appPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			content := fmt.Sprintf("# Global application defaults for llamawatcher.\nserver:\n  host: %s\n  port: 7860\n", host)
			if err := os.WriteFile(appPath, []byte(content), 0o644); err != nil {
				return fmt.Errorf("write %s: %w", appPath, err)
			}
			_, err = LoadAppConfig(configsDir)
			return err
		}
		return fmt.Errorf("read %s: %w", appPath, err)
	}

	var doc yaml.Node
	if err := yaml.Unmarshal(data, &doc); err != nil {
		return fmt.Errorf("parse %s: %w", appPath, err)
	}
	if doc.Kind == 0 {
		doc.Kind = yaml.DocumentNode
		doc.Content = []*yaml.Node{{Kind: yaml.MappingNode, Tag: "!!map"}}
	}
	if doc.Kind != yaml.DocumentNode || len(doc.Content) == 0 || doc.Content[0].Kind != yaml.MappingNode {
		return fmt.Errorf("unexpected YAML structure in %s", appPath)
	}
	root := doc.Content[0]
	var serverNode *yaml.Node
	for i := 0; i+1 < len(root.Content); i += 2 {
		if root.Content[i].Value == "server" {
			serverNode = root.Content[i+1]
			break
		}
	}
	if serverNode == nil {
		serverNode = &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
		root.Content = append(root.Content,
			&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "server"},
			serverNode,
		)
	}
	if serverNode.Kind != yaml.MappingNode {
		return fmt.Errorf("server section in %s must be a YAML mapping", appPath)
	}
	updatedHost := false
	for i := 0; i+1 < len(serverNode.Content); i += 2 {
		if serverNode.Content[i].Value == "host" {
			serverNode.Content[i+1].Kind = yaml.ScalarNode
			serverNode.Content[i+1].Tag = "!!str"
			serverNode.Content[i+1].Value = host
			updatedHost = true
			break
		}
	}
	if !updatedHost {
		serverNode.Content = append(serverNode.Content,
			&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "host"},
			&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: host},
		)
	}

	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	enc.SetIndent(2)
	if err := enc.Encode(&doc); err != nil {
		return fmt.Errorf("encode %s: %w", appPath, err)
	}
	_ = enc.Close()
	if err := os.WriteFile(appPath, buf.Bytes(), 0o644); err != nil {
		return fmt.Errorf("write %s: %w", appPath, err)
	}
	_, err = LoadAppConfig(configsDir)
	return err
}

// MergeEngineRuntimeDirs merges persisted per-engine runtime directories into AppConfig.Defaults.
func MergeEngineRuntimeDirs(app AppConfig, dirs map[string]string) AppConfig {
	if len(dirs) == 0 && len(app.Defaults.EngineRuntimeDirs) == 0 {
		return app
	}
	merged := make(map[string]string, len(app.Defaults.EngineRuntimeDirs)+len(dirs))
	for k, v := range app.Defaults.EngineRuntimeDirs {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			merged[NormalizeEngine(k)] = trimmed
		}
	}
	for k, v := range dirs {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			merged[NormalizeEngine(k)] = trimmed
		}
	}
	app.Defaults.EngineRuntimeDirs = merged
	return app
}

// MergeWorkspaceDirs merges persisted runtimes_dir, models_dir, per-engine runtime directories,
// and optional extra_models_dirs into AppConfig.Defaults.
func MergeWorkspaceDirs(app AppConfig, runtimesDir, modelsDir string, engineRuntimeDirs map[string]string, extraModelsDirs ...[]string) AppConfig {
	app = MergeEngineRuntimeDirs(app, engineRuntimeDirs)
	if trimmed := strings.TrimSpace(runtimesDir); trimmed != "" {
		app.Defaults.RuntimesDir = trimmed
	}
	if trimmed := strings.TrimSpace(modelsDir); trimmed != "" {
		app.Defaults.ModelsDir = trimmed
	}
	if len(extraModelsDirs) > 0 {
		var merged []string
		seen := map[string]struct{}{}
		if primary := strings.TrimSpace(app.Defaults.ModelsDir); primary != "" {
			seen[strings.ToLower(filepath.Clean(primary))] = struct{}{}
		}
		for _, list := range extraModelsDirs {
			for _, raw := range list {
				trimmed := strings.TrimSpace(raw)
				if trimmed == "" {
					continue
				}
				clean := filepath.Clean(trimmed)
				key := strings.ToLower(clean)
				if _, ok := seen[key]; ok {
					continue
				}
				seen[key] = struct{}{}
				merged = append(merged, clean)
			}
		}
		app.Defaults.ExtraModelsDirs = merged
	}
	return app
}

// MergeExtraRuntimesDirs merges additional runtime library directories into AppConfig.Defaults.
func MergeExtraRuntimesDirs(app AppConfig, extraRuntimesDirs []string) AppConfig {
	if len(extraRuntimesDirs) == 0 {
		app.Defaults.ExtraRuntimesDirs = nil
		return app
	}
	seen := map[string]struct{}{}
	if primary := strings.TrimSpace(app.Defaults.RuntimesDir); primary != "" {
		seen[strings.ToLower(filepath.Clean(primary))] = struct{}{}
	}
	var merged []string
	for _, raw := range extraRuntimesDirs {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			continue
		}
		clean := filepath.Clean(trimmed)
		key := strings.ToLower(clean)
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		merged = append(merged, clean)
	}
	app.Defaults.ExtraRuntimesDirs = merged
	return app
}

// LoadAllRunConfigs scans configsDir for *.yaml / *.yml files (excluding _* files).
func LoadAllRunConfigs(configsDir string) ([]RunConfig, error) {
	entries, err := os.ReadDir(configsDir)
	if err != nil {
		return nil, fmt.Errorf("read configs dir %s: %w", configsDir, err)
	}

	var configs []RunConfig
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if strings.HasPrefix(name, "_") {
			continue
		}
		ext := strings.ToLower(filepath.Ext(name))
		if ext != ".yaml" && ext != ".yml" {
			continue
		}
		id := strings.TrimSuffix(name, filepath.Ext(name))
		fullPath := filepath.Join(configsDir, name)
		rc, err := LoadRunConfigFile(fullPath, id)
		if err != nil {
			return nil, err
		}
		configs = append(configs, rc)
	}

	sort.Slice(configs, func(i, j int) bool {
		return strings.ToLower(configs[i].ID) < strings.ToLower(configs[j].ID)
	})
	return configs, nil
}

// LoadAllRunConfigsMulti scans all dirs for *.yaml / *.yml run configs (excluding _* files).
// Earlier directories take precedence on duplicate config IDs; missing extra directories are ignored.
func LoadAllRunConfigsMulti(dirs []string) ([]RunConfig, error) {
	if len(dirs) == 0 {
		return nil, nil
	}
	var out []RunConfig
	seen := map[string]bool{}
	for idx, rawDir := range dirs {
		dir := strings.TrimSpace(rawDir)
		if dir == "" {
			continue
		}
		cfgs, err := LoadAllRunConfigs(dir)
		if err != nil {
			if idx == 0 {
				return nil, err
			}
			continue
		}
		for _, rc := range cfgs {
			key := strings.ToLower(rc.ID)
			if seen[key] {
				continue
			}
			seen[key] = true
			out = append(out, rc)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		return strings.ToLower(out[i].ID) < strings.ToLower(out[j].ID)
	})
	return out, nil
}

// LoadRunConfigFile reads and parses a single run config YAML file.
func LoadRunConfigFile(path, id string) (RunConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return RunConfig{}, fmt.Errorf("read %s: %w", path, err)
	}
	rc, err := ParseRunConfigYAML(string(data), id)
	if err != nil {
		return RunConfig{}, fmt.Errorf("parse %s: %w", path, err)
	}
	populateRunConfigFileMeta(&rc, path)
	return rc, nil
}

// ParseRunConfigYAML parses raw YAML text into a RunConfig.
func ParseRunConfigYAML(rawYAML, id string) (RunConfig, error) {
	var rc RunConfig
	if err := yaml.Unmarshal([]byte(rawYAML), &rc); err != nil {
		return RunConfig{}, err
	}
	rc.ID = id
	rc.RawYAML = rawYAML
	rc.Engine = NormalizeEngine(rc.Engine)
	if rc.Name == "" {
		rc.Name = id
	}
	if rc.Host == "" {
		rc.Host = "127.0.0.1"
	}
	if rc.Port <= 0 {
		rc.Port = 8080
	}
	if rc.Priority == "" {
		rc.Priority = "normal"
	}
	return rc, nil
}

// ValidateID ensures config IDs are safe filenames without path traversal or leading underscores/dots.
func ValidateID(id string) error {
	if !validIDPattern.MatchString(id) || strings.Contains(id, "..") || strings.HasSuffix(id, ".") {
		return fmt.Errorf("invalid config id %q: use letters, digits, '.', '-' or '_' (cannot start with '_' or '.', end with '.', or contain '..')", id)
	}
	return nil
}

// SaveRunConfigYAML validates rawYAML and writes it to configsDir/<id>.yaml.
func SaveRunConfigYAML(configsDir, id, rawYAML string) (RunConfig, error) {
	if err := ValidateID(id); err != nil {
		return RunConfig{}, err
	}
	rc, err := ParseRunConfigYAML(rawYAML, id)
	if err != nil {
		return RunConfig{}, fmt.Errorf("invalid YAML: %w", err)
	}
	target := filepath.Join(configsDir, id+".yaml")
	// Preserve existing .yml filename if editing an existing .yml file.
	ymlTarget := filepath.Join(configsDir, id+".yml")
	if _, err := os.Stat(target); errors.Is(err, os.ErrNotExist) {
		if _, ymlErr := os.Stat(ymlTarget); ymlErr == nil {
			target = ymlTarget
		}
	}
	if err := os.WriteFile(target, []byte(rawYAML), 0o644); err != nil {
		return RunConfig{}, fmt.Errorf("write %s: %w", target, err)
	}
	populateRunConfigFileMeta(&rc, target)
	return rc, nil
}

func populateRunConfigFileMeta(rc *RunConfig, path string) {
	rc.FileName = filepath.Base(path)
	rc.FilePath = path
	if info, err := os.Stat(path); err == nil {
		rc.UpdatedAt = info.ModTime().UTC()
	}
}

// SetAllowRemoteRunYAML toggles allow_remote_run in configsDir/<id>.yaml while preserving YAML comments.
func SetAllowRemoteRunYAML(configsDir, id string, allow bool) (RunConfig, error) {
	if err := ValidateID(id); err != nil {
		return RunConfig{}, err
	}
	target := filepath.Join(configsDir, id+".yaml")
	if _, err := os.Stat(target); errors.Is(err, os.ErrNotExist) {
		ymlTarget := filepath.Join(configsDir, id+".yml")
		if _, ymlErr := os.Stat(ymlTarget); ymlErr == nil {
			target = ymlTarget
		}
	}
	data, err := os.ReadFile(target)
	if err != nil {
		return RunConfig{}, fmt.Errorf("read %s: %w", target, err)
	}
	var doc yaml.Node
	if err := yaml.Unmarshal(data, &doc); err != nil {
		return RunConfig{}, fmt.Errorf("parse %s: %w", target, err)
	}
	if doc.Kind != yaml.DocumentNode || len(doc.Content) == 0 {
		return RunConfig{}, fmt.Errorf("invalid YAML document in %s", target)
	}
	root := doc.Content[0]
	if root.Kind != yaml.MappingNode {
		return RunConfig{}, fmt.Errorf("expected top-level YAML mapping in %s", target)
	}

	foundIdx := -1
	for i := 0; i+1 < len(root.Content); i += 2 {
		if root.Content[i].Value == "allow_remote_run" {
			foundIdx = i
			break
		}
	}
	if allow {
		if foundIdx >= 0 {
			root.Content[foundIdx+1].Kind = yaml.ScalarNode
			root.Content[foundIdx+1].Tag = "!!bool"
			root.Content[foundIdx+1].Value = "true"
		} else {
			keyNode := &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "allow_remote_run"}
			valNode := &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!bool", Value: "true"}
			root.Content = append(root.Content, keyNode, valNode)
		}
	} else if foundIdx >= 0 {
		root.Content = append(root.Content[:foundIdx], root.Content[foundIdx+2:]...)
	}

	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	enc.SetIndent(2)
	if err := enc.Encode(&doc); err != nil {
		return RunConfig{}, fmt.Errorf("encode %s: %w", target, err)
	}
	_ = enc.Close()

	return SaveRunConfigYAML(configsDir, id, buf.String())
}

// BuildCommand resolves runtime paths, CLI flags, environment overrides, and validation warnings.
func BuildCommand(app AppConfig, rc RunConfig) CommandPreview {
	if rc.UsesPairMux() {
		return buildPairPreview(app, rc)
	}
	return buildSingleCommand(app, rc)
}

func buildSingleCommand(app AppConfig, rc RunConfig) CommandPreview {
	adapter, err := ResolveEngine(rc.Engine)
	if err != nil {
		return CommandPreview{
			Engine:       NormalizeEngine(rc.Engine),
			Env:          copyEnvMap(rc.Env),
			LaunchErrors: []string{err.Error()},
		}
	}
	return adapter.BuildCommand(app, rc)
}

func formatCommandLine(exe string, args []string) string {
	parts := make([]string, 0, len(args)+1)
	parts = append(parts, quoteArg(exe))
	for _, a := range args {
		parts = append(parts, quoteArg(a))
	}
	return strings.Join(parts, " ")
}

func quoteArg(s string) string {
	if s == "" || strings.ContainsAny(s, " \t\"") {
		return `"` + strings.ReplaceAll(s, `"`, `\"`) + `"`
	}
	return s
}

// CheckPortInUse probes whether a TCP listener is currently accepting connections on host:port.
func CheckPortInUse(host string, port int) bool {
	if port <= 0 {
		return false
	}
	h := strings.TrimSpace(host)
	if h == "" || h == "0.0.0.0" || h == "::" {
		h = "127.0.0.1"
	}
	conn, err := net.DialTimeout("tcp", fmt.Sprintf("%s:%d", h, port), 120*time.Millisecond)
	if err != nil {
		return false
	}
	_ = conn.Close()
	return true
}
