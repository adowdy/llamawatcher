package updater

import (
	"context"
	"encoding/json"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// IdleState is the result of probing the inference server for in-flight work.
type IdleState int

const (
	IdleUnknown IdleState = iota // could not tell (probe failed / unsupported engine)
	Idle                         // nothing running or queued
	Busy                         // at least one request running or queued
)

// ProbeIdle asks the inference server at endpoint whether it is serving requests.
// It tries Basalt/Strata's /v1/status first (concurrency + activity.in_flight), then llama.cpp's /slots.
func ProbeIdle(ctx context.Context, hc *http.Client, endpoint, apiKey string) IdleState {
	u, err := url.Parse(strings.TrimSpace(endpoint))
	if err != nil || u.Host == "" {
		return IdleUnknown
	}
	base := u.Scheme + "://" + u.Host

	var basalt struct {
		Concurrency *struct {
			Running int `json:"running"`
			Queued  int `json:"queued"`
		} `json:"concurrency"`
		Activity *struct {
			InFlight int `json:"in_flight"`
		} `json:"activity"`
	}
	if getJSON(ctx, hc, base+"/v1/status", apiKey, &basalt) && (basalt.Concurrency != nil || basalt.Activity != nil) {
		busy := 0
		if basalt.Concurrency != nil {
			busy += basalt.Concurrency.Running + basalt.Concurrency.Queued
		}
		if basalt.Activity != nil {
			busy += basalt.Activity.InFlight
		}
		if busy > 0 {
			return Busy
		}
		return Idle
	}

	var slots []struct {
		IsProcessing bool `json:"is_processing"`
	}
	if getJSON(ctx, hc, base+"/slots", apiKey, &slots) {
		for _, s := range slots {
			if s.IsProcessing {
				return Busy
			}
		}
		return Idle
	}
	return IdleUnknown
}

func getJSON(ctx context.Context, hc *http.Client, rawURL, apiKey string, out any) bool {
	cctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(cctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return false
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := hc.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false
	}
	return json.NewDecoder(resp.Body).Decode(out) == nil
}
