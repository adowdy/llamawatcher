package bench

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"
)

// Client talks to an OpenAI-compatible llama-server endpoint.
type Client struct {
	http *http.Client
}

func NewClient() *Client {
	return &Client{
		http: &http.Client{
			Timeout: 0, // per-call contexts control timeouts
		},
	}
}

type Message struct {
	Role             string     `json:"role"`
	Content          string     `json:"content,omitempty"`
	ReasoningContent string     `json:"reasoning_content,omitempty"`
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string     `json:"tool_call_id,omitempty"`
	Name             string     `json:"name,omitempty"`
}

type ToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function ToolCallFunction `json:"function"`
}

type ToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ToolDef struct {
	Type     string      `json:"type"`
	Function FunctionDef `json:"function"`
}

type FunctionDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

type ChatRequest struct {
	Model       string    `json:"model,omitempty"`
	Messages    []Message `json:"messages"`
	Tools       []ToolDef `json:"tools,omitempty"`
	ToolChoice  any       `json:"tool_choice,omitempty"`
	Temperature *float64  `json:"temperature,omitempty"`
	MaxTokens   int       `json:"max_tokens,omitempty"`
}

type ChatResult struct {
	Content         string
	Reasoning       string
	ToolCalls       []ToolCall
	HasToolCalls    bool
	FinishReason    string
	WallTimeMs      int64
	TTFTMs          int64
	PromptTokens    int
	ContentTokens   int
	ReasoningTokens int
	PromptTPS       float64
	GenTPS          float64
	Truncated       bool
	LoopAborted     bool
}

func (r ChatResult) TranscriptPreview() string {
	var b strings.Builder
	if r.Reasoning != "" {
		b.WriteString("[thinking]\n")
		b.WriteString(truncateText(strings.TrimSpace(r.Reasoning), 600))
		b.WriteString("\n")
	}
	if r.HasToolCalls {
		b.WriteString("[tool_calls]\n")
		for _, tc := range r.ToolCalls {
			b.WriteString(fmt.Sprintf("- %s(%s)\n", tc.Function.Name, truncateText(tc.Function.Arguments, 240)))
		}
	}
	if r.Content != "" {
		b.WriteString("[content]\n")
		b.WriteString(truncateText(strings.TrimSpace(r.Content), 900))
	}
	return b.String()
}

// FetchModelID queries GET /v1/models and returns the first advertised model ID if available.
func (c *Client) FetchModelID(ctx context.Context, endpointURL, apiKey string) (string, error) {
	url := strings.TrimRight(endpointURL, "/") + "/v1/models"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", err
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return "", fmt.Errorf("GET /v1/models HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var parsed struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return "", fmt.Errorf("decode /v1/models: %w", err)
	}
	if len(parsed.Data) == 0 {
		return "", fmt.Errorf("/v1/models returned no models")
	}
	return parsed.Data[0].ID, nil
}

// ChatStream executes a streaming /v1/chat/completions call, measuring TTFT, timings, reasoning tokens, and loop guards.
func (c *Client) ChatStream(ctx context.Context, endpointURL, apiKey string, reqBody ChatRequest) (ChatResult, error) {
	payload := struct {
		Model         string         `json:"model,omitempty"`
		Messages      []Message      `json:"messages"`
		Tools         []ToolDef      `json:"tools,omitempty"`
		ToolChoice    any            `json:"tool_choice,omitempty"`
		Temperature   *float64       `json:"temperature,omitempty"`
		MaxTokens     int            `json:"max_tokens,omitempty"`
		Stream        bool           `json:"stream"`
		StreamOptions map[string]any `json:"stream_options,omitempty"`
	}{
		Model:         reqBody.Model,
		Messages:      reqBody.Messages,
		Tools:         reqBody.Tools,
		ToolChoice:    reqBody.ToolChoice,
		Temperature:   reqBody.Temperature,
		MaxTokens:     reqBody.MaxTokens,
		Stream:        true,
		StreamOptions: map[string]any{"include_usage": true},
	}

	raw, err := json.Marshal(payload)
	if err != nil {
		return ChatResult{}, err
	}

	callCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	url := strings.TrimRight(endpointURL, "/") + "/v1/chat/completions"
	req, err := http.NewRequestWithContext(callCtx, http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		return ChatResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	start := time.Now()
	resp, err := c.http.Do(req)
	if err != nil {
		return ChatResult{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return ChatResult{}, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var (
		out          ChatResult
		contentBuf   strings.Builder
		reasoningBuf strings.Builder
		toolMap      = make(map[int]*ToolCall)
		firstTokenAt time.Time
		chunkCount   int
	)

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || !strings.HasPrefix(line, "data:") {
			continue
		}
		dataStr := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if dataStr == "[DONE]" {
			break
		}

		var chunk sseChunk
		if err := json.Unmarshal([]byte(dataStr), &chunk); err != nil {
			continue
		}

		if chunk.Usage != nil {
			if chunk.Usage.PromptTokens > 0 {
				out.PromptTokens = chunk.Usage.PromptTokens
			}
			if chunk.Usage.CompletionTokensDetails != nil && chunk.Usage.CompletionTokensDetails.ReasoningTokens > 0 {
				out.ReasoningTokens = chunk.Usage.CompletionTokensDetails.ReasoningTokens
			}
			if chunk.Usage.CompletionTokens > 0 {
				out.ContentTokens = max(0, chunk.Usage.CompletionTokens-out.ReasoningTokens)
			}
		}

		if chunk.Timings != nil {
			if chunk.Timings.PromptN > 0 && out.PromptTokens == 0 {
				out.PromptTokens = chunk.Timings.PromptN
			}
			if chunk.Timings.PromptPerSecond > 0 {
				out.PromptTPS = chunk.Timings.PromptPerSecond
			}
			if chunk.Timings.PredictedPerSecond > 0 {
				out.GenTPS = chunk.Timings.PredictedPerSecond
			}
			if chunk.Timings.PredictedN > 0 && out.ContentTokens == 0 && out.ReasoningTokens == 0 {
				out.ContentTokens = chunk.Timings.PredictedN
			}
		}

		for _, ch := range chunk.Choices {
			if ch.FinishReason != "" {
				out.FinishReason = ch.FinishReason
			}
			delta := ch.Delta
			if delta.ReasoningContent != "" {
				if firstTokenAt.IsZero() {
					firstTokenAt = time.Now()
				}
				reasoningBuf.WriteString(delta.ReasoningContent)
			}
			if delta.Content != "" {
				if firstTokenAt.IsZero() {
					firstTokenAt = time.Now()
				}
				contentBuf.WriteString(delta.Content)
			}
			for _, tc := range delta.ToolCalls {
				if firstTokenAt.IsZero() {
					firstTokenAt = time.Now()
				}
				entry, ok := toolMap[tc.Index]
				if !ok {
					entry = &ToolCall{Type: "function"}
					toolMap[tc.Index] = entry
				}
				if tc.ID != "" {
					entry.ID = tc.ID
				}
				if tc.Type != "" {
					entry.Type = tc.Type
				}
				if tc.Function.Name != "" {
					entry.Function.Name += tc.Function.Name
				}
				if tc.Function.Arguments != "" {
					entry.Function.Arguments += tc.Function.Arguments
				}
			}
		}

		chunkCount++
		// Periodic loop check so runaway models get stopped cleanly rather than hanging.
		if chunkCount%60 == 0 {
			if DetectRepetitionLoop(reasoningBuf.String()) || DetectRepetitionLoop(contentBuf.String()) {
				out.LoopAborted = true
				cancel()
				break
			}
		}
	}

	if err := scanner.Err(); err != nil && !out.LoopAborted && callCtx.Err() == nil {
		return ChatResult{}, err
	}

	out.WallTimeMs = time.Since(start).Milliseconds()
	if !firstTokenAt.IsZero() {
		out.TTFTMs = firstTokenAt.Sub(start).Milliseconds()
	} else {
		out.TTFTMs = out.WallTimeMs
	}

	rawContent := contentBuf.String()
	rawReasoning := reasoningBuf.String()
	if rawReasoning == "" {
		extractedThink, stripped, truncatedThink := splitThinkTags(rawContent)
		if extractedThink != "" {
			rawReasoning = extractedThink
			rawContent = stripped
		}
		if truncatedThink {
			out.Truncated = true
		}
	}

	out.Reasoning = rawReasoning
	out.Content = rawContent

	if len(toolMap) > 0 {
		indices := make([]int, 0, len(toolMap))
		for idx := range toolMap {
			indices = append(indices, idx)
		}
		sort.Ints(indices)
		for _, idx := range indices {
			out.ToolCalls = append(out.ToolCalls, *toolMap[idx])
		}
		out.HasToolCalls = true
	}

	if out.FinishReason == "length" {
		out.Truncated = true
	}

	// Fallback token accounting when server omits usage details.
	if out.ReasoningTokens == 0 && len(out.Reasoning) > 0 {
		estReason := max(1, len(out.Reasoning)/4)
		if out.ContentTokens > estReason {
			out.ReasoningTokens = estReason
			out.ContentTokens -= estReason
		} else {
			out.ReasoningTokens = estReason
		}
	}
	if out.ContentTokens == 0 && (len(out.Content) > 0 || out.HasToolCalls) {
		bytesOut := len(out.Content)
		for _, tc := range out.ToolCalls {
			bytesOut += len(tc.Function.Name) + len(tc.Function.Arguments) + 8
		}
		out.ContentTokens = max(1, bytesOut/4)
	}
	if out.GenTPS == 0 && out.WallTimeMs > out.TTFTMs {
		genSec := float64(out.WallTimeMs-out.TTFTMs) / 1000.0
		genToks := out.ContentTokens + out.ReasoningTokens
		if genSec > 0.05 && genToks > 0 {
			out.GenTPS = float64(genToks) / genSec
		}
	}

	return out, nil
}

type sseChunk struct {
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Delta        struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			ToolCalls        []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens            int `json:"prompt_tokens"`
		CompletionTokens        int `json:"completion_tokens"`
		CompletionTokensDetails *struct {
			ReasoningTokens int `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	} `json:"usage"`
	Timings *struct {
		PromptN            int     `json:"prompt_n"`
		PromptPerSecond    float64 `json:"prompt_per_second"`
		PredictedN         int     `json:"predicted_n"`
		PredictedPerSecond float64 `json:"predicted_per_second"`
	} `json:"timings"`
}

func splitThinkTags(s string) (reasoning string, cleaned string, unclosed bool) {
	startIdx := strings.Index(s, "<think>")
	if startIdx < 0 {
		return "", s, false
	}
	endIdx := strings.Index(s[startIdx+7:], "</think>")
	if endIdx < 0 {
		// Model ran out of tokens or aborted inside <think>.
		return strings.TrimSpace(s[startIdx+7:]), strings.TrimSpace(s[:startIdx]), true
	}
	endAbs := startIdx + 7 + endIdx
	think := strings.TrimSpace(s[startIdx+7 : endAbs])
	rest := strings.TrimSpace(s[:startIdx] + s[endAbs+8:])
	return think, rest, false
}

func ptrFloat(v float64) *float64 { return &v }
