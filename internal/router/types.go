package router

import "time"

// Config mirrors OpenAI model router configuration.
type Config struct {
	Enabled       bool              `json:"enabled"`
	Routes        map[string]string `json:"routes"`
	IdleUnloadSec int               `json:"idle_unload_sec"`
	APIKey        string            `json:"api_key,omitempty"`
	ModelsINIPath string            `json:"models_ini_path,omitempty"`
}

// Status summarizes live router activity and loaded alias lease state.
type Status struct {
	Enabled        bool              `json:"enabled"`
	ActiveAlias    string            `json:"active_alias,omitempty"`
	ActiveConfigID string            `json:"active_config_id,omitempty"`
	InFlight       int               `json:"in_flight"`
	LastRequestAt  time.Time         `json:"last_request_at,omitempty"`
	IdleUnloadSec  int               `json:"idle_unload_sec"`
	Routes         map[string]string `json:"routes"`
}
