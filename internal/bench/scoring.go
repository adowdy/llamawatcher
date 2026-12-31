package bench

import (
	"context"
	"errors"
	"math"
	"slices"
	"sort"
	"strings"
)

// classifyRequestErrorFlag distinguishes timeouts and context-overflow errors from generic HTTP failures.
func classifyRequestErrorFlag(err error) string {
	if err == nil {
		return ""
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "TIMEOUT"
	}
	msg := strings.ToLower(err.Error())
	if strings.Contains(msg, "deadline exceeded") {
		return "TIMEOUT"
	}
	if strings.Contains(msg, "exceed_context_size_error") ||
		strings.Contains(msg, "exceeds the context") ||
		strings.Contains(msg, "exceeds the available context") {
		return "CONTEXT_LIMIT"
	}
	return "HTTP_ERROR"
}

// DetectRepetitionLoop checks whether a response fell into a repetitive tail loop.
func DetectRepetitionLoop(text string) bool {
	s := strings.TrimSpace(text)
	if len(s) < 240 {
		return false
	}

	// 1. Exact short-block tail repeat (e.g., same phrase repeated >= 6 times at the end).
	tail := s
	if len(tail) > 1200 {
		tail = tail[len(tail)-1200:]
	}
	for blockLen := 24; blockLen <= 140; blockLen += 8 {
		if len(tail) < blockLen*5 {
			continue
		}
		needle := tail[len(tail)-blockLen:]
		if strings.TrimSpace(needle) == "" {
			continue
		}
		if strings.Count(tail, needle) >= 5 {
			return true
		}
	}

	// 2. Repeated 6-word n-grams dominating the tail.
	words := strings.Fields(tail)
	if len(words) >= 48 {
		counts := make(map[string]int, len(words))
		maxCount := 0
		for i := 0; i <= len(words)-6; i++ {
			gram := strings.Join(words[i:i+6], " ")
			counts[gram]++
			if counts[gram] > maxCount {
				maxCount = counts[gram]
			}
		}
		if maxCount >= 6 {
			return true
		}
	}

	return false
}

// FinalizeTaskScore computes efficiency flags and normalizes task metrics.
func FinalizeTaskScore(
	id, name, category string,
	rawScore float64,
	passed bool,
	weight float64,
	detail string,
	resp ChatResult,
	budget TaskBudget,
	extraFlags ...string,
) TaskResult {
	flags := make([]string, 0, len(extraFlags)+4)
	for _, f := range extraFlags {
		if f != "" && !slices.Contains(flags, f) {
			flags = append(flags, f)
		}
	}

	if resp.Truncated || resp.FinishReason == "length" {
		if !slices.Contains(flags, "TRUNCATED") {
			flags = append(flags, "TRUNCATED")
		}
		if strings.TrimSpace(resp.Content) == "" && resp.HasToolCalls == false {
			// Ran out of tokens while still thinking with zero final answer.
			rawScore = 0
			passed = false
		} else if rawScore > 60 {
			rawScore = 60
		}
	}

	if resp.LoopAborted || DetectRepetitionLoop(resp.Reasoning) || DetectRepetitionLoop(resp.Content) {
		if !slices.Contains(flags, "LOOP") {
			flags = append(flags, "LOOP")
		}
		if rawScore > 40 {
			rawScore = 40
		}
		passed = false
	}

	compTokens := resp.ContentTokens + resp.ReasoningTokens
	ratio := 0.0
	if compTokens > 0 {
		ratio = float64(resp.ReasoningTokens) / float64(compTokens)
	}

	if budget.MaxReasoningTokens > 0 && resp.ReasoningTokens > budget.MaxReasoningTokens && resp.ReasoningTokens > 500 {
		if !slices.Contains(flags, "OVERTHINK") {
			flags = append(flags, "OVERTHINK")
		}
	}

	if rawScore < 0 {
		rawScore = 0
	}
	if rawScore > 100 {
		rawScore = 100
	}

	return TaskResult{
		ID:              id,
		Name:            name,
		Category:        category,
		Passed:          passed,
		Score:           round1(rawScore),
		Weight:          weight,
		Detail:          detail,
		WallTimeMs:      resp.WallTimeMs,
		TTFTMs:          resp.TTFTMs,
		PromptTokens:    resp.PromptTokens,
		ContentTokens:   resp.ContentTokens,
		ReasoningTokens: resp.ReasoningTokens,
		TotalTokens:     resp.PromptTokens + compTokens,
		PromptTPS:       round1(resp.PromptTPS),
		GenTPS:          round1(resp.GenTPS),
		ReasoningRatio:  round3(ratio),
		Flags:           flags,
		Transcript:      truncateText(resp.TranscriptPreview(), 1600),
	}
}

// ComputeSummary aggregates task scores into Intelligence, Speed, Efficiency, and ValueScore.
func ComputeSummary(tasks []TaskResult) ScoreSummary {
	if len(tasks) == 0 {
		return ScoreSummary{Efficiency: 1.0}
	}

	var (
		weightedScoreSum float64
		weightSum        float64
		baseScoreSum     float64
		baseWeightSum    float64
		higherScoreSum   = make(map[int]float64)
		higherWeightSum  = make(map[int]float64)
		speedScoreSum    float64
		speedWeightSum   float64
		totalWallMs      int64
		ttftSum          int64
		ttftCount        int64
		promptTPSSum     float64
		promptTPSCount   int
		genTPSSum        float64
		genTPSCount      int
		passedCount      int
		reasoningSum     int
		contentSum       int
		overthinkTasks   int
		truncatedTasks   int
		loopTasks        int
		timeoutTasks     int
		allFlags         []string
	)

	for _, t := range tasks {
		w := t.Weight
		if w <= 0 {
			w = 1.0
		}
		weightedScoreSum += t.Score * w
		weightSum += w
		if t.Tier <= 2 {
			baseScoreSum += t.Score * w
			baseWeightSum += w
		} else {
			higherScoreSum[t.Tier] += t.Score * w
			higherWeightSum[t.Tier] += w
		}

		if t.Passed {
			passedCount++
		}
		totalWallMs += t.WallTimeMs
		if t.TTFTMs > 0 {
			ttftSum += t.TTFTMs
			ttftCount++
		}
		if t.PromptTPS > 0 {
			promptTPSSum += t.PromptTPS
			promptTPSCount++
		}
		if t.GenTPS > 0 {
			genTPSSum += t.GenTPS
			genTPSCount++
		}
		reasoningSum += t.ReasoningTokens
		contentSum += t.ContentTokens

		// Task responsiveness score (0-100) from wall-clock time-to-solution.
		// Smooth log-like curve: <=2.5s -> 100, ~10s -> 80, ~30s -> 55, ~90s -> 25, >=180s -> 10.
		sec := float64(t.WallTimeMs) / 1000.0
		taskSpeed := 100.0
		if sec > 2.5 {
			taskSpeed = 100.0 - 24.0*math.Log2(sec/2.5)
		}
		if t.TTFTMs > 4000 {
			taskSpeed -= math.Min(15.0, float64(t.TTFTMs-4000)/1000.0)
		}
		if taskSpeed < 5 {
			taskSpeed = 5
		}
		if taskSpeed > 100 {
			taskSpeed = 100
		}
		if !(t.WallTimeMs == 0 && !t.Passed) {
			speedScoreSum += taskSpeed * w
			speedWeightSum += w
		}

		for _, f := range t.Flags {
			if !slices.Contains(allFlags, f) {
				allFlags = append(allFlags, f)
			}
			switch f {
			case "OVERTHINK":
				overthinkTasks++
			case "TRUNCATED":
				truncatedTasks++
			case "LOOP":
				loopTasks++
			case "TIMEOUT":
				timeoutTasks++
			}
		}
	}

	intel := weightedScoreSum / weightSum
	maxIntel := 100.0
	if baseWeightSum > 0 && len(higherWeightSum) > 0 {
		intel = baseScoreSum / baseWeightSum
		tiers := make([]int, 0, len(higherWeightSum))
		for tier := range higherWeightSum {
			tiers = append(tiers, tier)
		}
		sort.Ints(tiers)
		for _, tier := range tiers {
			if hw := higherWeightSum[tier]; hw > 0 {
				intel += (higherScoreSum[tier] / hw) * 0.50
				maxIntel += 50.0
			}
		}
	}
	speed := 0.0
	if speedWeightSum > 0 {
		speed = speedScoreSum / speedWeightSum
	}

	eff := 1.0 - float64(overthinkTasks)*0.05 - float64(truncatedTasks)*0.08 - float64(loopTasks)*0.15 - float64(timeoutTasks)*0.10
	totalComp := reasoningSum + contentSum
	overheadPct := 0.0
	if totalComp > 0 {
		overheadPct = (float64(reasoningSum) / float64(totalComp)) * 100.0
		if overheadPct > 75.0 {
			eff -= math.Min(0.10, (overheadPct-75.0)/250.0)
		}
	}
	if eff < 0.40 {
		eff = 0.40
	}

	value := intel * (0.75 + 0.25*(speed/100.0)) * eff

	avgTTFT := int64(0)
	if ttftCount > 0 {
		avgTTFT = ttftSum / ttftCount
	}
	avgPromptTPS := 0.0
	if promptTPSCount > 0 {
		avgPromptTPS = promptTPSSum / float64(promptTPSCount)
	}
	avgGenTPS := 0.0
	if genTPSCount > 0 {
		avgGenTPS = genTPSSum / float64(genTPSCount)
	}

	return ScoreSummary{
		Intelligence:         round1(intel),
		MaxIntelligence:      round1(maxIntel),
		SpeedScore:           round1(speed),
		Efficiency:           round3(eff),
		ValueScore:           round1(value),
		PassedTasks:          passedCount,
		TotalTasks:           len(tasks),
		TotalWallSec:         round2(float64(totalWallMs) / 1000.0),
		AvgTTFTMs:            avgTTFT,
		AvgPromptTPS:         round1(avgPromptTPS),
		AvgGenTPS:            round1(avgGenTPS),
		SpeedTier:            ClassifySpeedTier(round1(avgGenTPS)),
		TotalReasoningTokens: reasoningSum,
		TotalContentTokens:   contentSum,
		ReasoningOverheadPct: round1(overheadPct),
		Flags:                allFlags,
	}
}

// ClassifySpeedTier maps a real measured generation speed (avgGenTPS > 0) to its speed-tier badge.
// Returns nil when avgGenTPS <= 0 so unmeasured or failed runs never receive synthetic speed badges.
func ClassifySpeedTier(avgGenTPS float64) *SpeedTierInfo {
	if avgGenTPS <= 0 || math.IsNaN(avgGenTPS) || math.IsInf(avgGenTPS, 0) {
		return nil
	}
	switch {
	case avgGenTPS < 5.0:
		return &SpeedTierInfo{
			ID:          "xslow",
			Label:       "xslow",
			Range:       "<5 tok/s",
			Description: "Below 5 tok/s — too slow for interactive chat or agentic loops.",
		}
	case avgGenTPS < 15.0:
		return &SpeedTierInfo{
			ID:          "slow",
			Label:       "slow",
			Range:       "5–15 tok/s",
			Description: "5–15 tok/s — human reading pace; usable for patient background or async tasks.",
		}
	case avgGenTPS < 30.0:
		return &SpeedTierInfo{
			ID:          "medium",
			Label:       "medium",
			Range:       "15–30 tok/s",
			Description: "15–30 tok/s — viable for background/cron agent jobs where you are not waiting live.",
		}
	case avgGenTPS < 50.0:
		return &SpeedTierInfo{
			ID:          "med-high",
			Label:       "med-high",
			Range:       "30–50 tok/s",
			Description: "30–50 tok/s — minimum sweet spot where live pair-coding and interactive agent workflows feel viable.",
		}
	case avgGenTPS < 90.0:
		return &SpeedTierInfo{
			ID:          "fast",
			Label:       "fast",
			Range:       "50–90 tok/s",
			Description: "50–90 tok/s — comfort zone: snappy, responsive daily-driver agent throughput.",
		}
	default:
		return &SpeedTierInfo{
			ID:          "xfast",
			Label:       "xfast",
			Range:       "90+ tok/s",
			Description: "90+ tok/s — they've gone to plaid! Ultra-fast interactive agent & multi-step task-chain throughput.",
		}
	}
}

// NormalizeSpeedTier migrates legacy saved speed-tier labels to the current short scale
// (xslow | slow | medium | med-high | fast | xfast) and backfills nil tiers when avgGenTPS > 0.
func NormalizeSpeedTier(tier *SpeedTierInfo, avgGenTPS float64) *SpeedTierInfo {
	if tier == nil {
		if avgGenTPS > 0 {
			return ClassifySpeedTier(avgGenTPS)
		}
		return nil
	}
	cp := *tier
	switch cp.ID {
	case "too-slow":
		cp.ID = "xslow"
		cp.Label = "xslow"
	case "human-reading":
		cp.ID = "slow"
		cp.Label = "slow"
	case "agentic-poor":
		cp.ID = "medium"
		cp.Label = "medium"
	case "agentic-medium":
		cp.ID = "med-high"
		cp.Label = "med-high"
	case "agentic-fast":
		cp.ID = "fast"
		cp.Label = "fast"
	case "agentic-plaid":
		cp.ID = "xfast"
		cp.Label = "xfast"
	}
	return &cp
}

func round1(v float64) float64 { return math.Round(v*10) / 10 }
func round2(v float64) float64 { return math.Round(v*100) / 100 }
func round3(v float64) float64 { return math.Round(v*1000) / 1000 }

func truncateText(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max] + "\n...[truncated]"
}
