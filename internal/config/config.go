package config

import (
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

var validIDPattern = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9_-]*$`)

// AppConfig holds global defaults loaded from configs/_app.yaml.
type AppConfig struct {
	Server   ServerConfig   `yaml:"server" json:"server"`
	Defaults DefaultsConfig `yaml:"defaults" json:"defaults"`
}

type ServerConfig struct {
	Host string `yaml:"host" json:"host"`
	Port int    `yaml:"port" json:"port"`
}

type DefaultsConfig struct {
	RuntimeDir        string `yaml:"runtime_dir" json:"runtime_dir"`
	Binary            string `yaml:"binary" json:"binary"`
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
	Name        string            `yaml:"name" json:"name"`
	Description string            `yaml:"description" json:"description"`
	RuntimeDir  string            `yaml:"runtime_dir" json:"runtime_dir"`
	Binary      string            `yaml:"binary" json:"binary"`
	Priority    string            `yaml:"priority" json:"priority"`
	AutoRestart bool              `yaml:"auto_restart" json:"auto_restart"`
	HealthPath  string            `yaml:"health_path" json:"health_path"`
	Env         map[string]string `yaml:"env" json:"env"`
	Host        string            `yaml:"host" json:"host"`
	Port        int               `yaml:"port" json:"port"`
	Model       string            `yaml:"model" json:"model"`
	MMProj      string            `yaml:"mmproj" json:"mmproj"`
	Args        map[string]any    `yaml:"args" json:"args"`
	ExtraArgs   []string          `yaml:"extra_args" json:"extra_args"`
}

// CommandPreview describes the exact executable, argv, env, and validation status for a RunConfig.
type CommandPreview struct {
	ExePath      string            `json:"exe_path"`
	WorkingDir   string            `json:"working_dir"`
	Args         []string          `json:"args"`
	CommandLine  string            `json:"command_line"`
	Env          map[string]string `json:"env"`
	HealthURL    string            `json:"health_url"`
	EndpointURL  string            `json:"endpoint_url"`
	Warnings     []string          `json:"warnings"`
	LaunchErrors []string          `json:"launch_errors"`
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
	rc.FileName = filepath.Base(path)
	rc.FilePath = path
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

// ValidateID ensures config IDs are safe filenames without path traversal or leading underscores.
func ValidateID(id string) error {
	if !validIDPattern.MatchString(id) {
		return fmt.Errorf("invalid config id %q: use letters, digits, '-' or '_' (cannot start with '_')", id)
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
	rc.FileName = filepath.Base(target)
	rc.FilePath = target
	return rc, nil
}

// BuildCommand resolves runtime paths, CLI flags, environment overrides, and validation warnings.
func BuildCommand(app AppConfig, rc RunConfig) CommandPreview {
	runtimeDir := strings.TrimSpace(rc.RuntimeDir)
	if runtimeDir == "" {
		runtimeDir = strings.TrimSpace(app.Defaults.RuntimeDir)
	}
	binary := strings.TrimSpace(rc.Binary)
	if binary == "" {
		binary = strings.TrimSpace(app.Defaults.Binary)
	}
	if binary == "" {
		binary = DefaultBinaryName()
	}

	exePath := binary
	if runtimeDir != "" && !filepath.IsAbs(binary) {
		exePath = filepath.Join(runtimeDir, binary)
	}

	var args []string
	if rc.Host != "" {
		args = append(args, "--host", rc.Host)
	}
	if rc.Port > 0 {
		args = append(args, "--port", fmt.Sprintf("%d", rc.Port))
	}
	if strings.TrimSpace(rc.Model) != "" {
		args = append(args, "--model", rc.Model)
	}
	if strings.TrimSpace(rc.MMProj) != "" {
		args = append(args, "--mmproj", rc.MMProj)
	}

	// Deterministic flag order for readable command previews.
	keys := make([]string, 0, len(rc.Args))
	for k := range rc.Args {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	for _, k := range keys {
		flag := k
		if !strings.HasPrefix(flag, "-") {
			flag = "--" + flag
		}
		val := rc.Args[k]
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

	for _, extra := range rc.ExtraArgs {
		if strings.TrimSpace(extra) != "" {
			args = append(args, extra)
		}
	}

	var warnings []string
	var launchErrors []string

	if runtimeDir == "" {
		launchErrors = append(launchErrors, "runtime_dir is empty")
	} else if info, err := os.Stat(runtimeDir); err != nil || !info.IsDir() {
		launchErrors = append(launchErrors, fmt.Sprintf("runtime_dir not found: %s", runtimeDir))
	}

	if info, err := os.Stat(exePath); err != nil || info.IsDir() {
		launchErrors = append(launchErrors, fmt.Sprintf("binary not found: %s", exePath))
	}

	if strings.TrimSpace(rc.Model) == "" {
		launchErrors = append(launchErrors, "model path is empty")
	} else if _, err := os.Stat(rc.Model); err != nil {
		warnings = append(warnings, fmt.Sprintf("model file not found on disk: %s", rc.Model))
	}

	if strings.TrimSpace(rc.MMProj) != "" {
		if _, err := os.Stat(rc.MMProj); err != nil {
			warnings = append(warnings, fmt.Sprintf("mmproj file not found on disk: %s", rc.MMProj))
		}
	}

	healthPath := strings.TrimSpace(rc.HealthPath)
	if healthPath == "" {
		healthPath = app.Defaults.HealthPath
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

	env := make(map[string]string, len(rc.Env))
	for k, v := range rc.Env {
		env[k] = v
	}

	return CommandPreview{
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
