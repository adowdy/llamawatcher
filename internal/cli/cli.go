package cli

import (
	"bytes"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/adowdy/llamawatcher/internal/instance"
	"github.com/adowdy/llamawatcher/internal/settings"
)

const offlineAgentGuide = `# LlamaWatcher CLI & Agent Guide (Offline Reference)

Run against a local daemon (auto-discovered via data/instance.json) or a remote gateway (--url + --token / LLAMAWATCHER_URL + LLAMAWATCHER_TOKEN). Pass --insecure (or LLAMAWATCHER_INSECURE_TLS=1) when connecting to a self-signed HTTPS endpoint.

## Subcommands
- llamawatcher agent-guide          Fetch live /llms.txt guide (or print this reference)
- llamawatcher env [--json]         One-shot hardware, GPUs, runner status, configs, and suites
- llamawatcher status [--json]      Current inference runner state
- llamawatcher configs [--json]     List configs and remote-run approval status
- llamawatcher run <id> [--wait-healthy] [--timeout 180]
- llamawatcher stop
- llamawatcher restart [id] [--wait-healthy] [--timeout 180]
- llamawatcher logs [--tail 50]     Bounded recent server logs
- llamawatcher bench suites | run <suite> [--wait] [--timeout 600] | history [--last 5]
- llamawatcher version               Print the stamped build commit
- llamawatcher update [--apply]      Check the release channel (apply only when no instance is running)
- llamawatcher autostart enable|disable|status   Manage login autostart for this executable

## RunConfig YAML Schema (configs/<id>.yaml)
- name, description, engine (llama.cpp | basalt | strata), runtime_dir, binary, host, port
- model, mmproj, auto_restart, allow_remote_run (bool; admin-approved for remote Runner tokens)
- env: map of env vars (use ${secret:name} instead of literal credentials)
- args: map of engine CLI flags (use ${secret_file:engine_api_key} for api-key-file)
- extra_args: list of raw extra CLI tokens
`

// IsSubcommand reports whether arg matches a LlamaWatcher CLI client subcommand.
func IsSubcommand(arg string) bool {
	switch strings.ToLower(strings.TrimSpace(arg)) {
	case "agent-guide", "env", "status", "configs", "run", "stop", "restart", "logs", "bench", "version", "update", "autostart":
		return true
	default:
		return false
	}
}

type commonOpts struct {
	URL      string
	Token    string
	Home     string
	JSONOut  bool
	Insecure bool
}

// Run executes a CLI subcommand and returns a process exit code.
func Run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		return 2
	}
	sub := strings.ToLower(strings.TrimSpace(args[0]))
	rest := args[1:]

	var err error
	switch sub {
	case "agent-guide":
		err = runAgentGuide(rest, stdout)
	case "env":
		err = runEnv(rest, stdout)
	case "status":
		err = runStatus(rest, stdout)
	case "configs":
		err = runConfigs(rest, stdout)
	case "run":
		err = runStartOrRestart(rest, "/api/runner/start", true, stdout)
	case "restart":
		err = runStartOrRestart(rest, "/api/runner/restart", false, stdout)
	case "stop":
		err = runStop(rest, stdout)
	case "logs":
		err = runLogs(rest, stdout)
	case "bench":
		err = runBench(rest, stdout)
	case "version":
		err = runVersion(rest, stdout)
	case "update":
		err = runUpdate(rest, stdout)
	case "autostart":
		err = runAutostart(rest, stdout)
	default:
		err = fmt.Errorf("unknown subcommand %q", sub)
	}
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 1
	}
	return 0
}

// reorderFlags places flag arguments before positional arguments so flags work before or after <id>.
func reorderFlags(args []string, valueFlags map[string]bool) []string {
	var flagsPart, posPart []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			posPart = append(posPart, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flagsPart = append(flagsPart, a)
			name := strings.TrimLeft(a, "-")
			if !strings.Contains(name, "=") && valueFlags[name] && i+1 < len(args) {
				flagsPart = append(flagsPart, args[i+1])
				i++
			}
			continue
		}
		posPart = append(posPart, a)
	}
	return append(flagsPart, posPart...)
}

func registerCommonFlags(fs *flag.FlagSet, opts *commonOpts) map[string]bool {
	fs.StringVar(&opts.URL, "url", "", "LlamaWatcher server URL (defaults to LLAMAWATCHER_URL or data/instance.json)")
	fs.StringVar(&opts.Token, "token", "", "Bearer API token (defaults to LLAMAWATCHER_TOKEN)")
	fs.StringVar(&opts.Home, "home", "", "LlamaWatcher home directory for instance discovery")
	fs.BoolVar(&opts.JSONOut, "json", false, "Print raw JSON response")
	fs.BoolVar(&opts.Insecure, "insecure", false, "Skip TLS certificate verification for self-signed HTTPS endpoints (or set LLAMAWATCHER_INSECURE_TLS=1)")
	return map[string]bool{"url": true, "token": true, "home": true}
}

func resolveInsecureTLS(opts commonOpts) bool {
	if opts.Insecure {
		return true
	}
	v := strings.ToLower(strings.TrimSpace(os.Getenv("LLAMAWATCHER_INSECURE_TLS")))
	return v == "1" || v == "true" || v == "yes"
}

func resolveURL(opts commonOpts) string {
	if u := strings.TrimSpace(opts.URL); u != "" {
		return strings.TrimRight(u, "/")
	}
	if u := strings.TrimSpace(os.Getenv("LLAMAWATCHER_URL")); u != "" {
		return strings.TrimRight(u, "/")
	}
	baseDir := settings.ResolveBaseDir(opts.Home)
	if info, err := instance.Read(filepath.Join(baseDir, "data")); err == nil && strings.TrimSpace(info.URL) != "" {
		return strings.TrimRight(strings.TrimSpace(info.URL), "/")
	}
	return "http://127.0.0.1:7860"
}

func resolveToken(opts commonOpts) string {
	if t := strings.TrimSpace(opts.Token); t != "" {
		return t
	}
	return strings.TrimSpace(os.Getenv("LLAMAWATCHER_TOKEN"))
}

func doAPIRequest(opts commonOpts, method, path string, payload any, timeout time.Duration) (int, []byte, error) {
	baseURL := resolveURL(opts)
	var body io.Reader
	if payload != nil {
		b, err := json.Marshal(payload)
		if err != nil {
			return 0, nil, err
		}
		body = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, baseURL+path, body)
	if err != nil {
		return 0, nil, err
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if tok := resolveToken(opts); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	if timeout <= 0 {
		timeout = 15 * time.Second
	}
	client := &http.Client{Timeout: timeout}
	if resolveInsecureTLS(opts) {
		tr := &http.Transport{
			TLSClientConfig: &tls.Config{InsecureSkipVerify: true}, //nolint:gosec // explicitly requested via --insecure / LLAMAWATCHER_INSECURE_TLS
		}
		defer tr.CloseIdleConnections()
		client.Transport = tr
	}
	resp, err := client.Do(req)
	if err != nil {
		if isTLSCertError(err) {
			return 0, nil, fmt.Errorf("request %s %s: %w (hint: trust your local CA with 'mkcert -install', connect using the certificate hostname via --url, or pass --insecure / LLAMAWATCHER_INSECURE_TLS=1 for self-signed certs)", method, baseURL+path, err)
		}
		return 0, nil, fmt.Errorf("request %s %s: %w", method, baseURL+path, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if err != nil {
		return resp.StatusCode, nil, err
	}
	if resp.StatusCode >= 400 {
		var errBody map[string]any
		if json.Unmarshal(data, &errBody) == nil {
			if msg, ok := errBody["error"].(string); ok && msg != "" {
				if code, hasCode := errBody["code"].(string); hasCode && code != "" {
					return resp.StatusCode, data, fmt.Errorf("HTTP %d (%s): %s", resp.StatusCode, code, msg)
				}
				return resp.StatusCode, data, fmt.Errorf("HTTP %d: %s", resp.StatusCode, msg)
			}
		}
		return resp.StatusCode, data, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(data)))
	}
	return resp.StatusCode, data, nil
}

func isTLSCertError(err error) bool {
	var unknownAuth x509.UnknownAuthorityError
	var hostErr x509.HostnameError
	var invalidErr x509.CertificateInvalidError
	var recordErr tls.RecordHeaderError
	return errors.As(err, &unknownAuth) || errors.As(err, &hostErr) || errors.As(err, &invalidErr) || errors.As(err, &recordErr)
}

func runAgentGuide(args []string, stdout io.Writer) error {
	var opts commonOpts
	fs := flag.NewFlagSet("agent-guide", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	vf := registerCommonFlags(fs, &opts)
	if err := fs.Parse(reorderFlags(args, vf)); err != nil {
		return err
	}
	_, data, err := doAPIRequest(opts, http.MethodGet, "/llms.txt", nil, 4*time.Second)
	if err == nil && len(data) > 0 {
		_, _ = stdout.Write(data)
		if data[len(data)-1] != '\n' {
			fmt.Fprintln(stdout)
		}
		return nil
	}
	fmt.Fprint(stdout, offlineAgentGuide)
	return nil
}

func runEnv(args []string, stdout io.Writer) error {
	var opts commonOpts
	fs := flag.NewFlagSet("env", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	vf := registerCommonFlags(fs, &opts)
	if err := fs.Parse(reorderFlags(args, vf)); err != nil {
		return err
	}
	_, data, err := doAPIRequest(opts, http.MethodGet, "/api/agent/env", nil, 10*time.Second)
	if err != nil {
		return err
	}
	if opts.JSONOut {
		fmt.Fprintln(stdout, string(data))
		return nil
	}
	var envResp struct {
		Role          string `json:"role"`
		AllowBench    bool   `json:"allow_bench"`
		RuntimesCount int    `json:"runtimes_count"`
		ModelsCount   int    `json:"models_count"`
		System        struct {
			CPUCount    int     `json:"cpu_count"`
			MemTotalMiB uint64  `json:"mem_total_mib"`
			MemUsedMiB  uint64  `json:"mem_used_mib"`
		} `json:"system"`
		GPUs struct {
			Available bool `json:"available"`
			GPUs      []struct {
				Index         int    `json:"index"`
				Name          string `json:"name"`
				MemoryUsedMiB uint64 `json:"memory_used_mib"`
				MemoryTotalMiB uint64 `json:"memory_total_mib"`
			} `json:"gpus"`
		} `json:"gpus"`
		ActiveStatus struct {
			State          string `json:"state"`
			ActiveConfigID string `json:"active_config_id"`
			Port           int    `json:"port"`
		} `json:"active_status"`
		Configs []struct {
			ID             string `json:"id"`
			Engine         string `json:"engine"`
			Port           int    `json:"port"`
			AllowRemoteRun bool   `json:"allow_remote_run"`
		} `json:"configs"`
		Suites []struct {
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"suites"`
	}
	if err := json.Unmarshal(data, &envResp); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "Role: %s (allow_bench=%v)\n", envResp.Role, envResp.AllowBench)
	fmt.Fprintf(stdout, "System: %d CPUs, %.1f/%.1f GiB RAM\n", envResp.System.CPUCount, float64(envResp.System.MemUsedMiB)/1024.0, float64(envResp.System.MemTotalMiB)/1024.0)
	if envResp.GPUs.Available {
		for _, g := range envResp.GPUs.GPUs {
			fmt.Fprintf(stdout, "GPU %d: %s (%d/%d MiB VRAM)\n", g.Index, g.Name, g.MemoryUsedMiB, g.MemoryTotalMiB)
		}
	}
	fmt.Fprintf(stdout, "Runner: %s", envResp.ActiveStatus.State)
	if envResp.ActiveStatus.ActiveConfigID != "" {
		fmt.Fprintf(stdout, " (%s :%d)", envResp.ActiveStatus.ActiveConfigID, envResp.ActiveStatus.Port)
	}
	fmt.Fprintf(stdout, "\nRuntimes: %d · Models: %d\nConfigs:\n", envResp.RuntimesCount, envResp.ModelsCount)
	for _, c := range envResp.Configs {
		app := "unapproved"
		if c.AllowRemoteRun {
			app = "approved"
		}
		fmt.Fprintf(stdout, "  - %s (%s, :%d, %s)\n", c.ID, c.Engine, c.Port, app)
	}
	fmt.Fprintf(stdout, "Suites: ")
	names := make([]string, 0, len(envResp.Suites))
	for _, s := range envResp.Suites {
		names = append(names, s.ID)
	}
	fmt.Fprintln(stdout, strings.Join(names, ", "))
	return nil
}

func runStatus(args []string, stdout io.Writer) error {
	var opts commonOpts
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	vf := registerCommonFlags(fs, &opts)
	if err := fs.Parse(reorderFlags(args, vf)); err != nil {
		return err
	}
	_, data, err := doAPIRequest(opts, http.MethodGet, "/api/status", nil, 10*time.Second)
	if err != nil {
		return err
	}
	if opts.JSONOut {
		fmt.Fprintln(stdout, string(data))
		return nil
	}
	var st struct {
		State          string `json:"state"`
		ActiveConfigID string `json:"active_config_id"`
		Engine         string `json:"engine"`
		EndpointURL    string `json:"endpoint_url"`
		HealthDetail   string `json:"health_detail"`
	}
	if err := json.Unmarshal(data, &st); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "state=%s config=%s engine=%s endpoint=%s detail=%q\n",
		st.State, st.ActiveConfigID, st.Engine, st.EndpointURL, st.HealthDetail)
	return nil
}

func runConfigs(args []string, stdout io.Writer) error {
	var opts commonOpts
	fs := flag.NewFlagSet("configs", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	vf := registerCommonFlags(fs, &opts)
	if err := fs.Parse(reorderFlags(args, vf)); err != nil {
		return err
	}
	_, data, err := doAPIRequest(opts, http.MethodGet, "/api/configs", nil, 10*time.Second)
	if err != nil {
		return err
	}
	if opts.JSONOut {
		fmt.Fprintln(stdout, string(data))
		return nil
	}
	var resp struct {
		Configs []struct {
			Config struct {
				ID             string `json:"id"`
				Name           string `json:"name"`
				Engine         string `json:"engine"`
				Port           int    `json:"port"`
				AllowRemoteRun bool   `json:"allow_remote_run"`
			} `json:"config"`
		} `json:"configs"`
	}
	if err := json.Unmarshal(data, &resp); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "%-24s %-10s %-8s %-6s %s\n", "ID", "ENGINE", "REMOTE", "PORT", "NAME")
	for _, item := range resp.Configs {
		c := item.Config
		remote := "no"
		if c.AllowRemoteRun {
			remote = "yes"
		}
		fmt.Fprintf(stdout, "%-24s %-10s %-8s %-6d %s\n", c.ID, c.Engine, remote, c.Port, c.Name)
	}
	return nil
}

func runStartOrRestart(args []string, endpoint string, requireID bool, stdout io.Writer) error {
	var opts commonOpts
	var waitHealthy bool
	var timeoutSec int
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	vf := registerCommonFlags(fs, &opts)
	fs.BoolVar(&waitHealthy, "wait-healthy", false, "Block until runner reaches healthy state or exits")
	fs.IntVar(&timeoutSec, "timeout", 180, "Wait timeout in seconds")
	vf["timeout"] = true
	if err := fs.Parse(reorderFlags(args, vf)); err != nil {
		return err
	}
	id := strings.TrimSpace(fs.Arg(0))
	if requireID && id == "" {
		return errors.New("usage: llamawatcher run <config-id> [--wait-healthy] [--timeout 180]")
	}
	path := endpoint
	httpTimeout := 15 * time.Second
	if waitHealthy {
		if timeoutSec <= 0 {
			timeoutSec = 180
		}
		path += fmt.Sprintf("?wait=healthy&timeout=%d", timeoutSec)
		httpTimeout = time.Duration(timeoutSec+15) * time.Second
	}
	payload := map[string]string{}
	if id != "" {
		payload["id"] = id
	}
	_, data, err := doAPIRequest(opts, http.MethodPost, path, payload, httpTimeout)
	if err != nil {
		return err
	}
	if opts.JSONOut {
		fmt.Fprintln(stdout, string(data))
		return nil
	}
	var st struct {
		State          string `json:"state"`
		ActiveConfigID string `json:"active_config_id"`
		EndpointURL    string `json:"endpoint_url"`
	}
	_ = json.Unmarshal(data, &st)
	fmt.Fprintf(stdout, "state=%s config=%s endpoint=%s\n", st.State, st.ActiveConfigID, st.EndpointURL)
	return nil
}

func runStop(args []string, stdout io.Writer) error {
	var opts commonOpts
	fs := flag.NewFlagSet("stop", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	vf := registerCommonFlags(fs, &opts)
	if err := fs.Parse(reorderFlags(args, vf)); err != nil {
		return err
	}
	_, data, err := doAPIRequest(opts, http.MethodPost, "/api/runner/stop", nil, 15*time.Second)
	if err != nil {
		return err
	}
	if opts.JSONOut {
		fmt.Fprintln(stdout, string(data))
		return nil
	}
	fmt.Fprintln(stdout, "stopped")
	return nil
}

func runLogs(args []string, stdout io.Writer) error {
	var opts commonOpts
	var tail int
	fs := flag.NewFlagSet("logs", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	vf := registerCommonFlags(fs, &opts)
	fs.IntVar(&tail, "tail", 50, "Number of recent log lines to display")
	vf["tail"] = true
	if err := fs.Parse(reorderFlags(args, vf)); err != nil {
		return err
	}
	if tail <= 0 {
		tail = 50
	}
	if tail > 500 {
		tail = 500
	}
	_, data, err := doAPIRequest(opts, http.MethodGet, "/api/logs", nil, 10*time.Second)
	if err != nil {
		return err
	}
	if opts.JSONOut {
		fmt.Fprintln(stdout, string(data))
		return nil
	}
	var resp struct {
		Logs []struct {
			Stream  string `json:"stream"`
			Message string `json:"message"`
		} `json:"logs"`
	}
	if err := json.Unmarshal(data, &resp); err != nil {
		return err
	}
	start := 0
	if len(resp.Logs) > tail {
		start = len(resp.Logs) - tail
	}
	for _, entry := range resp.Logs[start:] {
		fmt.Fprintf(stdout, "[%s] %s\n", entry.Stream, entry.Message)
	}
	return nil
}

func runBench(args []string, stdout io.Writer) error {
	if len(args) == 0 {
		return errors.New("usage: llamawatcher bench <suites|run <suite>|history>")
	}
	sub := strings.ToLower(strings.TrimSpace(args[0]))
	rest := args[1:]

	switch sub {
	case "suites":
		var opts commonOpts
		fs := flag.NewFlagSet("bench suites", flag.ContinueOnError)
		fs.SetOutput(io.Discard)
		vf := registerCommonFlags(fs, &opts)
		if err := fs.Parse(reorderFlags(rest, vf)); err != nil {
			return err
		}
		_, data, err := doAPIRequest(opts, http.MethodGet, "/api/bench/suites", nil, 10*time.Second)
		if err != nil {
			return err
		}
		if opts.JSONOut {
			fmt.Fprintln(stdout, string(data))
			return nil
		}
		var resp struct {
			Suites []struct {
				ID       string `json:"id"`
				Category string `json:"category"`
				Name     string `json:"name"`
			} `json:"suites"`
		}
		if err := json.Unmarshal(data, &resp); err != nil {
			return err
		}
		for _, s := range resp.Suites {
			fmt.Fprintf(stdout, "%-20s %-10s %s\n", s.ID, s.Category, s.Name)
		}
		return nil

	case "run":
		var opts commonOpts
		var wait bool
		var timeoutSec int
		fs := flag.NewFlagSet("bench run", flag.ContinueOnError)
		fs.SetOutput(io.Discard)
		vf := registerCommonFlags(fs, &opts)
		fs.BoolVar(&wait, "wait", false, "Wait until benchmark suite finishes")
		fs.IntVar(&timeoutSec, "timeout", 600, "Wait timeout in seconds")
		vf["timeout"] = true
		if err := fs.Parse(reorderFlags(rest, vf)); err != nil {
			return err
		}
		suiteID := strings.TrimSpace(fs.Arg(0))
		if suiteID == "" {
			return errors.New("usage: llamawatcher bench run <suite-id> [--wait] [--timeout 600]")
		}
		path := "/api/bench/run"
		httpTimeout := 15 * time.Second
		if wait {
			if timeoutSec <= 0 {
				timeoutSec = 600
			}
			path += "?wait=true&timeout=" + strconv.Itoa(timeoutSec)
			httpTimeout = time.Duration(timeoutSec+15) * time.Second
		}
		_, data, err := doAPIRequest(opts, http.MethodPost, path, map[string]string{"suite_id": suiteID}, httpTimeout)
		if err != nil {
			return err
		}
		if opts.JSONOut {
			fmt.Fprintln(stdout, string(data))
			return nil
		}
		var rec struct {
			RunID   string `json:"run_id"`
			Status  string `json:"status"`
			SuiteID string `json:"suite_id"`
			Summary struct {
				Intelligence float64  `json:"intelligence"`
				SpeedScore   float64  `json:"speed_score"`
				ValueScore   float64  `json:"value_score"`
				AvgTTFTMs    int64    `json:"avg_ttft_ms"`
				AvgGenTPS    float64  `json:"avg_gen_tps"`
				Flags        []string `json:"flags"`
			} `json:"summary"`
		}
		_ = json.Unmarshal(data, &rec)
		fmt.Fprintf(stdout, "run=%s suite=%s status=%s intelligence=%.1f speed=%.1f value=%.1f ttft=%dms gen=%.1f tok/s flags=%v\n",
			rec.RunID, rec.SuiteID, rec.Status, rec.Summary.Intelligence, rec.Summary.SpeedScore, rec.Summary.ValueScore,
			rec.Summary.AvgTTFTMs, rec.Summary.AvgGenTPS, rec.Summary.Flags)
		return nil

	case "history":
		var opts commonOpts
		var last int
		fs := flag.NewFlagSet("bench history", flag.ContinueOnError)
		fs.SetOutput(io.Discard)
		vf := registerCommonFlags(fs, &opts)
		fs.IntVar(&last, "last", 5, "Number of recent runs to show")
		vf["last"] = true
		if err := fs.Parse(reorderFlags(rest, vf)); err != nil {
			return err
		}
		_, data, err := doAPIRequest(opts, http.MethodGet, "/api/bench/state", nil, 10*time.Second)
		if err != nil {
			return err
		}
		if opts.JSONOut {
			fmt.Fprintln(stdout, string(data))
			return nil
		}
		var resp struct {
			History []struct {
				ConfigID string `json:"config_id"`
				SuiteID  string `json:"suite_id"`
				Status   string `json:"status"`
				Summary  struct {
					Intelligence float64  `json:"intelligence"`
					SpeedScore   float64  `json:"speed_score"`
					ValueScore   float64  `json:"value_score"`
					AvgGenTPS    float64  `json:"avg_gen_tps"`
					Flags        []string `json:"flags"`
				} `json:"summary"`
			} `json:"history"`
		}
		if err := json.Unmarshal(data, &resp); err != nil {
			return err
		}
		limit := len(resp.History)
		if last > 0 && last < limit {
			limit = last
		}
		for _, h := range resp.History[:limit] {
			fmt.Fprintf(stdout, "%-18s %-12s %-10s intel=%.1f speed=%.1f val=%.1f gen=%.1f flags=%v\n",
				h.ConfigID, h.SuiteID, h.Status, h.Summary.Intelligence, h.Summary.SpeedScore, h.Summary.ValueScore, h.Summary.AvgGenTPS, h.Summary.Flags)
		}
		return nil

	default:
		return fmt.Errorf("unknown bench subcommand %q", sub)
	}
}
