package auth

import (
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	sessionCookieName = "lw_session"
	pbkdf2Iterations  = 210000
	sessionTTL        = 7 * 24 * time.Hour
	minPasswordLen    = 10
)

type credentialsFile struct {
	Username           string    `json:"username"`
	SaltHex            string    `json:"salt_hex"`
	HashHex            string    `json:"hash_hex"`
	Iterations         int       `json:"iterations"`
	MustChangePassword bool      `json:"must_change_password"`
	UpdatedAt          time.Time `json:"updated_at"`
}

type sessionEntry struct {
	Username  string    `json:"username"`
	ExpiresAt time.Time `json:"expires_at"`
}

type attemptBucket struct {
	Failures    int
	WindowStart time.Time
	LockedUntil time.Time
}

// Manager handles password authentication, salted PBKDF2 hashing, rate limiting, and session cookies.
type Manager struct {
	mu           sync.Mutex
	credPath     string
	sessionsPath string
	creds        credentialsFile
	sessions     map[string]sessionEntry // sha256(token) -> sessionEntry
	attempts     map[string]*attemptBucket
}

// NewManager loads or initializes auth credentials. If first run, bootstrapPassword is non-empty.
func NewManager(dataDir string) (*Manager, string, error) {
	if err := os.MkdirAll(dataDir, 0o700); err != nil {
		return nil, "", fmt.Errorf("create auth dir %s: %w", dataDir, err)
	}
	m := &Manager{
		credPath:     filepath.Join(dataDir, "auth.json"),
		sessionsPath: filepath.Join(dataDir, "sessions.json"),
		sessions:     make(map[string]sessionEntry),
		attempts:     make(map[string]*attemptBucket),
	}

	bootstrapPwd := ""
	if err := m.loadCredentials(); err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return nil, "", err
		}
		pwd, err := m.initRandomCredentials()
		if err != nil {
			return nil, "", err
		}
		bootstrapPwd = pwd
	}
	_ = m.loadSessions()
	return m, bootstrapPwd, nil
}

// ResetPassword generates and saves a new temporary admin password (marked MustChangePassword=true).
func (m *Manager) ResetPassword() (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	pwd, err := m.setCredentialsLocked("admin", "", true)
	if err != nil {
		return "", err
	}
	m.sessions = make(map[string]sessionEntry)
	_ = m.saveSessionsLocked()
	return pwd, nil
}

func (m *Manager) initRandomCredentials() (string, error) {
	return m.setCredentialsLocked("admin", "", true)
}

func (m *Manager) setCredentialsLocked(username, explicitPwd string, mustChange bool) (string, error) {
	pwd := explicitPwd
	if pwd == "" {
		var err error
		pwd, err = generateReadablePassword()
		if err != nil {
			return "", err
		}
	}
	salt := make([]byte, 16)
	if _, err := rand.Read(salt); err != nil {
		return "", err
	}
	dk, err := pbkdf2.Key(sha256.New, pwd, salt, pbkdf2Iterations, 32)
	if err != nil {
		return "", err
	}
	m.creds = credentialsFile{
		Username:           username,
		SaltHex:            hex.EncodeToString(salt),
		HashHex:            hex.EncodeToString(dk),
		Iterations:         pbkdf2Iterations,
		MustChangePassword: mustChange,
		UpdatedAt:          time.Now().UTC(),
	}
	b, err := json.MarshalIndent(m.creds, "", "  ")
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(m.credPath, b, 0o600); err != nil {
		return "", err
	}
	return pwd, nil
}

func (m *Manager) loadCredentials() error {
	data, err := os.ReadFile(m.credPath)
	if err != nil {
		return err
	}
	var c credentialsFile
	if err := json.Unmarshal(data, &c); err != nil {
		return fmt.Errorf("parse %s: %w", m.credPath, err)
	}
	if c.Username == "" || c.SaltHex == "" || c.HashHex == "" || c.Iterations <= 0 {
		return fmt.Errorf("corrupt credentials file: %s", m.credPath)
	}
	m.creds = c
	return nil
}

func (m *Manager) loadSessions() error {
	data, err := os.ReadFile(m.sessionsPath)
	if err != nil {
		return err
	}
	var loaded map[string]sessionEntry
	if err := json.Unmarshal(data, &loaded); err != nil {
		return err
	}
	now := time.Now()
	for k, v := range loaded {
		if v.ExpiresAt.After(now) {
			m.sessions[k] = v
		}
	}
	return nil
}

func (m *Manager) saveSessionsLocked() error {
	now := time.Now()
	for k, v := range m.sessions {
		if !v.ExpiresAt.After(now) {
			delete(m.sessions, k)
		}
	}
	b, err := json.Marshal(m.sessions)
	if err != nil {
		return err
	}
	return os.WriteFile(m.sessionsPath, b, 0o600)
}

func (m *Manager) verifyPasswordLocked(password string) bool {
	salt, err := hex.DecodeString(m.creds.SaltHex)
	if err != nil {
		return false
	}
	wantHash, err := hex.DecodeString(m.creds.HashHex)
	if err != nil {
		return false
	}
	gotHash, err := pbkdf2.Key(sha256.New, password, salt, m.creds.Iterations, len(wantHash))
	if err != nil {
		return false
	}
	return subtle.ConstantTimeCompare(gotHash, wantHash) == 1
}

// VerifyLogin checks rate limit and credentials, returning a new raw session token on success.
func (m *Manager) VerifyLogin(remoteAddr, username, password string) (token string, mustChange bool, retryAfterSec int, err error) {
	ip := extractClientIP(remoteAddr)
	now := time.Now()

	m.mu.Lock()
	defer m.mu.Unlock()

	b := m.attempts[ip]
	if b != nil && b.LockedUntil.After(now) {
		return "", false, int(b.LockedUntil.Sub(now).Seconds()) + 1, errors.New("too many failed attempts; wait before retrying")
	}

	userOK := subtle.ConstantTimeCompare([]byte(strings.TrimSpace(username)), []byte(m.creds.Username)) == 1
	pwdOK := m.verifyPasswordLocked(password)
	if !userOK || !pwdOK {
		if b == nil || now.Sub(b.WindowStart) > 5*time.Minute {
			b = &attemptBucket{WindowStart: now}
			m.attempts[ip] = b
		}
		b.Failures++
		if b.Failures >= 5 {
			b.LockedUntil = now.Add(60 * time.Second)
		}
		return "", false, 0, errors.New("invalid username or password")
	}

	delete(m.attempts, ip)
	tok, err := m.issueSessionLocked(m.creds.Username)
	if err != nil {
		return "", false, 0, err
	}
	return tok, m.creds.MustChangePassword, 0, nil
}

func (m *Manager) issueSessionLocked(username string) (string, error) {
	raw := make([]byte, 32)
	if _, err := rand.Read(raw); err != nil {
		return "", err
	}
	token := hex.EncodeToString(raw)
	m.sessions[hashToken(token)] = sessionEntry{
		Username:  username,
		ExpiresAt: time.Now().Add(sessionTTL),
	}
	_ = m.saveSessionsLocked()
	return token, nil
}

// ChangePassword verifies currentPwd, enforces minimum strength, updates stored hash, and rotates sessions.
func (m *Manager) ChangePassword(currentPwd, newPwd string) (string, error) {
	if len(newPwd) < minPasswordLen {
		return "", fmt.Errorf("new password must be at least %d characters", minPasswordLen)
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if !m.verifyPasswordLocked(currentPwd) {
		return "", errors.New("current password is incorrect")
	}
	if _, err := m.setCredentialsLocked(m.creds.Username, newPwd, false); err != nil {
		return "", err
	}
	m.sessions = make(map[string]sessionEntry)
	return m.issueSessionLocked(m.creds.Username)
}

func (m *Manager) validateRequest(r *http.Request) (sessionEntry, bool) {
	c, err := r.Cookie(sessionCookieName)
	if err != nil || c.Value == "" {
		return sessionEntry{}, false
	}
	key := hashToken(c.Value)
	m.mu.Lock()
	defer m.mu.Unlock()
	ent, ok := m.sessions[key]
	if !ok {
		return sessionEntry{}, false
	}
	if !ent.ExpiresAt.After(time.Now()) {
		delete(m.sessions, key)
		_ = m.saveSessionsLocked()
		return sessionEntry{}, false
	}
	return ent, true
}

func (m *Manager) revokeRequest(r *http.Request) {
	c, err := r.Cookie(sessionCookieName)
	if err != nil || c.Value == "" {
		return
	}
	key := hashToken(c.Value)
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.sessions[key]; ok {
		delete(m.sessions, key)
		_ = m.saveSessionsLocked()
	}
}

// Middleware secures all /api/* endpoints except auth bootstrap routes and sets security headers.
func (m *Manager) Middleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Frame-Options", "DENY")
		w.Header().Set("Referrer-Policy", "no-referrer")

		// Block cross-site state-changing requests as defense-in-depth alongside SameSite=Lax.
		if r.Method != http.MethodGet && r.Method != http.MethodHead && r.Method != http.MethodOptions {
			if strings.EqualFold(r.Header.Get("Sec-Fetch-Site"), "cross-site") {
				writeAuthError(w, http.StatusForbidden, "cross-site request blocked")
				return
			}
		}

		switch r.URL.Path {
		case "/api/auth/status":
			m.handleAuthStatus(w, r)
			return
		case "/api/auth/login":
			if r.Method != http.MethodPost {
				writeAuthError(w, http.StatusMethodNotAllowed, "method not allowed")
				return
			}
			m.handleLogin(w, r)
			return
		case "/api/auth/logout":
			if r.Method != http.MethodPost {
				writeAuthError(w, http.StatusMethodNotAllowed, "method not allowed")
				return
			}
			m.handleLogout(w, r)
			return
		case "/api/auth/change-password":
			if r.Method != http.MethodPost {
				writeAuthError(w, http.StatusMethodNotAllowed, "method not allowed")
				return
			}
			if _, ok := m.validateRequest(r); !ok {
				writeAuthError(w, http.StatusUnauthorized, "authentication required")
				return
			}
			m.handleChangePassword(w, r)
			return
		}

		if strings.HasPrefix(r.URL.Path, "/api/") {
			if _, ok := m.validateRequest(r); !ok {
				writeAuthError(w, http.StatusUnauthorized, "authentication required")
				return
			}
		}

		next.ServeHTTP(w, r)
	})
}

func (m *Manager) handleAuthStatus(w http.ResponseWriter, r *http.Request) {
	ent, ok := m.validateRequest(r)
	m.mu.Lock()
	mustChange := m.creds.MustChangePassword
	m.mu.Unlock()
	if !ok {
		writeAuthJSON(w, http.StatusOK, map[string]any{
			"authenticated": false,
		})
		return
	}
	writeAuthJSON(w, http.StatusOK, map[string]any{
		"authenticated":        true,
		"username":             ent.Username,
		"must_change_password": mustChange,
	})
}

func (m *Manager) handleLogin(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 16*1024)
	var body struct {
		Username string `json:"username"`
		Password string `json:"password"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeAuthError(w, http.StatusBadRequest, "invalid login request")
		return
	}
	token, mustChange, retrySec, err := m.VerifyLogin(r.RemoteAddr, body.Username, body.Password)
	if err != nil {
		if retrySec > 0 {
			w.Header().Set("Retry-After", fmt.Sprintf("%d", retrySec))
			writeAuthError(w, http.StatusTooManyRequests, err.Error())
			return
		}
		writeAuthError(w, http.StatusUnauthorized, err.Error())
		return
	}
	setSessionCookie(w, r, token, sessionTTL)
	writeAuthJSON(w, http.StatusOK, map[string]any{
		"authenticated":        true,
		"username":             strings.TrimSpace(body.Username),
		"must_change_password": mustChange,
	})
}

func (m *Manager) handleLogout(w http.ResponseWriter, r *http.Request) {
	m.revokeRequest(r)
	setSessionCookie(w, r, "", -1)
	writeAuthJSON(w, http.StatusOK, map[string]any{"authenticated": false})
}

func (m *Manager) handleChangePassword(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 16*1024)
	var body struct {
		CurrentPassword string `json:"current_password"`
		NewPassword     string `json:"new_password"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeAuthError(w, http.StatusBadRequest, "invalid password change request")
		return
	}
	token, err := m.ChangePassword(body.CurrentPassword, body.NewPassword)
	if err != nil {
		writeAuthError(w, http.StatusBadRequest, err.Error())
		return
	}
	setSessionCookie(w, r, token, sessionTTL)
	writeAuthJSON(w, http.StatusOK, map[string]any{
		"ok":                   true,
		"must_change_password": false,
	})
}

func setSessionCookie(w http.ResponseWriter, r *http.Request, val string, maxAge time.Duration) {
	http.SetCookie(w, &http.Cookie{
		Name:     sessionCookieName,
		Value:    val,
		Path:     "/",
		HttpOnly: true,
		SameSite: http.SameSiteLaxMode,
		Secure:   r.TLS != nil || strings.EqualFold(r.Header.Get("X-Forwarded-Proto"), "https"),
		MaxAge:   int(maxAge.Seconds()),
	})
}

func hashToken(token string) string {
	sum := sha256.Sum256([]byte(token))
	return hex.EncodeToString(sum[:])
}

func extractClientIP(remoteAddr string) string {
	host, _, err := net.SplitHostPort(remoteAddr)
	if err == nil && host != "" {
		return host
	}
	return remoteAddr
}

func generateReadablePassword() (string, error) {
	const alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789"
	raw := make([]byte, 16)
	if _, err := rand.Read(raw); err != nil {
		return "", err
	}
	out := make([]byte, 0, 19)
	for i, b := range raw {
		if i > 0 && i%4 == 0 {
			out = append(out, '-')
		}
		out = append(out, alphabet[int(b)%len(alphabet)])
	}
	return string(out), nil
}

func writeAuthJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeAuthError(w http.ResponseWriter, code int, msg string) {
	writeAuthJSON(w, code, map[string]string{"error": msg})
}
