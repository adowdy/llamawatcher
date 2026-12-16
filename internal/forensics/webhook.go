package forensics

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// SendWebhook posts a structured crash/recovery notification (Discord/Slack/generic JSON compatible).
func SendWebhook(ctx context.Context, client *http.Client, webhookURL string, rec CrashRecord) error {
	target := strings.TrimSpace(webhookURL)
	if target == "" {
		return nil
	}
	if client == nil {
		client = &http.Client{Timeout: 8 * time.Second}
	}
	msg := fmt.Sprintf("[LlamaWatcher] %s on %s (%s): %s (exit=%d)",
		strings.ToUpper(rec.EventType), rec.ConfigID, rec.Category, rec.Summary, rec.ExitCode)
	payload := map[string]any{
		"event":            rec.EventType,
		"config_id":        rec.ConfigID,
		"config_name":      rec.ConfigName,
		"engine":           rec.Engine,
		"category":         rec.Category,
		"summary":          rec.Summary,
		"exit_code":        rec.ExitCode,
		"restart_attempt":  rec.RestartAttempt,
		"matched_patterns": rec.MatchedPatterns,
		"excerpt":          rec.Excerpt,
		"timestamp":        rec.Timestamp,
		"content":          msg, // Discord compatibility
		"text":             msg, // Slack compatibility
	}
	b, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, bytes.NewReader(b))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", "LlamaWatcher")
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("webhook returned HTTP %d", resp.StatusCode)
	}
	return nil
}
