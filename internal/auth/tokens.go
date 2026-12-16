package auth

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// Role defines the authorization tier for an authenticated caller.
type Role string

const (
	RoleAdmin    Role = "admin"
	RoleRunner   Role = "runner"
	RoleObserver Role = "observer"
)

// Principal describes the authenticated identity attached to an HTTP request context.
type Principal struct {
	Role       Role
	Username   string
	TokenID    string
	TokenLabel string
	AllowBench bool
}

type principalCtxKey struct{}

// WithPrincipal attaches p to ctx.
func WithPrincipal(ctx context.Context, p Principal) context.Context {
	return context.WithValue(ctx, principalCtxKey{}, p)
}

// PrincipalFromContext extracts the authenticated Principal from ctx, if present.
func PrincipalFromContext(ctx context.Context) (Principal, bool) {
	if ctx == nil {
		return Principal{}, false
	}
	p, ok := ctx.Value(principalCtxKey{}).(Principal)
	return p, ok
}

// TokenMeta describes a persisted remote API token without its secret hash or raw value.
type TokenMeta struct {
	ID         string     `json:"id"`
	Label      string     `json:"label"`
	Role       Role       `json:"role"`
	AllowBench bool       `json:"allow_bench"`
	CreatedAt  time.Time  `json:"created_at"`
	ExpiresAt  *time.Time `json:"expires_at,omitempty"`
	LastUsedAt *time.Time `json:"last_used_at,omitempty"`
	LastIP     string     `json:"last_ip,omitempty"`
}

type tokenRecord struct {
	TokenMeta
	Hash string `json:"hash"`
}

func (m *Manager) loadTokens() error {
	data, err := os.ReadFile(m.tokensPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	var records []tokenRecord
	if err := json.Unmarshal(data, &records); err != nil {
		return err
	}
	now := time.Now()
	for _, rec := range records {
		if rec.Hash == "" || rec.ID == "" {
			continue
		}
		if rec.ExpiresAt != nil && !rec.ExpiresAt.After(now) {
			continue
		}
		m.tokens[rec.Hash] = rec
	}
	return nil
}

func (m *Manager) saveTokensLocked() error {
	dir := filepath.Dir(m.tokensPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	now := time.Now()
	records := make([]tokenRecord, 0, len(m.tokens))
	for h, rec := range m.tokens {
		if rec.ExpiresAt != nil && !rec.ExpiresAt.After(now) {
			delete(m.tokens, h)
			continue
		}
		records = append(records, rec)
	}
	sort.Slice(records, func(i, j int) bool {
		return records[i].CreatedAt.After(records[j].CreatedAt)
	})
	b, err := json.MarshalIndent(records, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "tokens-*.json.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(b); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return os.Rename(tmpName, m.tokensPath)
}

// CreateToken issues a new scoped bearer token (observer or runner) and returns the raw secret once.
func (m *Manager) CreateToken(label string, role Role, allowBench bool, ttl time.Duration) (string, TokenMeta, error) {
	label = strings.TrimSpace(label)
	if label == "" {
		return "", TokenMeta{}, errors.New("token label is required")
	}
	switch role {
	case RoleObserver:
		allowBench = false
	case RoleRunner:
	default:
		return "", TokenMeta{}, fmt.Errorf("invalid token role %q: must be observer or runner", role)
	}

	idBytes := make([]byte, 8)
	if _, err := rand.Read(idBytes); err != nil {
		return "", TokenMeta{}, err
	}
	tokBytes := make([]byte, 32)
	if _, err := rand.Read(tokBytes); err != nil {
		return "", TokenMeta{}, err
	}
	rawToken := "lw_tok_" + hex.EncodeToString(tokBytes)
	now := time.Now().UTC()
	var exp *time.Time
	if ttl > 0 {
		t := now.Add(ttl)
		exp = &t
	}
	rec := tokenRecord{
		TokenMeta: TokenMeta{
			ID:         "tok_" + hex.EncodeToString(idBytes),
			Label:      label,
			Role:       role,
			AllowBench: allowBench,
			CreatedAt:  now,
			ExpiresAt:  exp,
		},
		Hash: hashToken(rawToken),
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.tokens[rec.Hash] = rec
	if err := m.saveTokensLocked(); err != nil {
		delete(m.tokens, rec.Hash)
		return "", TokenMeta{}, err
	}
	return rawToken, rec.TokenMeta, nil
}

// ListTokens returns metadata for all active (non-expired) remote tokens.
func (m *Manager) ListTokens() []TokenMeta {
	m.mu.Lock()
	defer m.mu.Unlock()
	now := time.Now()
	out := make([]TokenMeta, 0, len(m.tokens))
	for h, rec := range m.tokens {
		if rec.ExpiresAt != nil && !rec.ExpiresAt.After(now) {
			delete(m.tokens, h)
			continue
		}
		out = append(out, rec.TokenMeta)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].CreatedAt.After(out[j].CreatedAt)
	})
	return out
}

// RevokeToken deletes a token by ID.
func (m *Manager) RevokeToken(id string) error {
	id = strings.TrimSpace(id)
	if id == "" {
		return errors.New("missing token id")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	var targetHash string
	for h, rec := range m.tokens {
		if rec.ID == id {
			targetHash = h
			break
		}
	}
	if targetHash == "" {
		return fmt.Errorf("token not found: %s", id)
	}
	prev := m.tokens[targetHash]
	delete(m.tokens, targetHash)
	if err := m.saveTokensLocked(); err != nil {
		m.tokens[targetHash] = prev
		return err
	}
	return nil
}

// RevokeAllTokens invalidates all issued remote bearer tokens.
func (m *Manager) RevokeAllTokens() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	prev := m.tokens
	m.tokens = make(map[string]tokenRecord)
	if err := m.saveTokensLocked(); err != nil {
		m.tokens = prev
		return err
	}
	return nil
}

// ValidateBearerToken authenticates an Authorization: Bearer lw_tok_... header.
func (m *Manager) ValidateBearerToken(r *http.Request) (Principal, bool) {
	if r == nil {
		return Principal{}, false
	}
	authz := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(authz) < 8 || !strings.EqualFold(authz[:7], "bearer ") {
		return Principal{}, false
	}
	raw := strings.TrimSpace(authz[7:])
	if !strings.HasPrefix(raw, "lw_tok_") {
		return Principal{}, false
	}
	key := hashToken(raw)
	now := time.Now().UTC()
	ip := extractClientIP(r.RemoteAddr)

	m.mu.Lock()
	defer m.mu.Unlock()
	if m.setupRequired {
		return Principal{}, false
	}
	rec, ok := m.tokens[key]
	if !ok {
		return Principal{}, false
	}
	if rec.ExpiresAt != nil && !rec.ExpiresAt.After(now) {
		delete(m.tokens, key)
		_ = m.saveTokensLocked()
		return Principal{}, false
	}
	needsSave := rec.LastUsedAt == nil || now.Sub(*rec.LastUsedAt) > 30*time.Second || rec.LastIP != ip
	rec.LastUsedAt = &now
	rec.LastIP = ip
	m.tokens[key] = rec
	if needsSave {
		_ = m.saveTokensLocked()
	}
	return Principal{
		Role:       rec.Role,
		TokenID:    rec.ID,
		TokenLabel: rec.Label,
		AllowBench: rec.AllowBench,
	}, true
}

func (m *Manager) handleTokenRoutes(w http.ResponseWriter, r *http.Request) bool {
	path := r.URL.Path
	if path != "/api/tokens" && path != "/api/tokens/revoke-all" && !strings.HasPrefix(path, "/api/tokens/") {
		return false
	}

	// Token management is strictly admin-session only; never allow bearer tokens to manage tokens.
	if _, ok := m.validateRequest(r); !ok {
		if _, bearerOK := m.ValidateBearerToken(r); bearerOK {
			writeAuthJSON(w, http.StatusForbidden, map[string]string{
				"error": "token management requires an admin browser session",
				"code":  "insufficient_role",
			})
			return true
		}
		writeAuthError(w, http.StatusUnauthorized, "admin authentication required")
		return true
	}

	switch {
	case path == "/api/tokens" && r.Method == http.MethodGet:
		writeAuthJSON(w, http.StatusOK, map[string]any{"tokens": m.ListTokens()})
		return true

	case path == "/api/tokens" && r.Method == http.MethodPost:
		r.Body = http.MaxBytesReader(w, r.Body, 16*1024)
		var body struct {
			Label      string `json:"label"`
			Role       Role   `json:"role"`
			AllowBench bool   `json:"allow_bench"`
			TTLHrs     int    `json:"ttl_hours"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			writeAuthError(w, http.StatusBadRequest, "invalid token request")
			return true
		}
		if body.Role == "" {
			body.Role = RoleRunner
		}
		var ttl time.Duration
		if body.TTLHrs > 0 {
			ttl = time.Duration(body.TTLHrs) * time.Hour
		}
		raw, meta, err := m.CreateToken(body.Label, body.Role, body.AllowBench, ttl)
		if err != nil {
			writeAuthError(w, http.StatusBadRequest, err.Error())
			return true
		}
		writeAuthJSON(w, http.StatusCreated, map[string]any{
			"token": raw,
			"meta":  meta,
		})
		return true

	case path == "/api/tokens/revoke-all" && r.Method == http.MethodPost:
		if err := m.RevokeAllTokens(); err != nil {
			writeAuthError(w, http.StatusInternalServerError, err.Error())
			return true
		}
		writeAuthJSON(w, http.StatusOK, map[string]any{"ok": true, "tokens": []TokenMeta{}})
		return true

	case strings.HasPrefix(path, "/api/tokens/") && r.Method == http.MethodDelete:
		id := strings.TrimPrefix(path, "/api/tokens/")
		if strings.Contains(id, "/") || id == "" {
			writeAuthError(w, http.StatusBadRequest, "invalid token id")
			return true
		}
		if err := m.RevokeToken(id); err != nil {
			writeAuthError(w, http.StatusNotFound, err.Error())
			return true
		}
		writeAuthJSON(w, http.StatusOK, map[string]any{"deleted": id, "tokens": m.ListTokens()})
		return true

	default:
		writeAuthError(w, http.StatusMethodNotAllowed, "method not allowed")
		return true
	}
}
