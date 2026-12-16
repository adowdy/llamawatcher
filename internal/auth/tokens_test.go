package auth

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestScopedBearerTokensLifecycleAndMiddleware(t *testing.T) {
	dir := t.TempDir()
	mgr, err := NewManager(dir)
	if err != nil {
		t.Fatal(err)
	}

	var gotPrincipal Principal
	var hadPrincipal bool
	protected := mgr.Middleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPrincipal, hadPrincipal = PrincipalFromContext(r.Context())
		w.WriteHeader(http.StatusOK)
	}))

	// Complete initial admin setup to unlock auth.
	setupReq := httptest.NewRequest(http.MethodPost, "/api/auth/setup", strings.NewReader(`{"username":"admin","password":"StrongAdminPassword123"}`))
	setupReq.RemoteAddr = "127.0.0.1:1234"
	setupRec := httptest.NewRecorder()
	protected.ServeHTTP(setupRec, setupReq)
	if setupRec.Code != http.StatusOK {
		t.Fatalf("setup failed: %d %s", setupRec.Code, setupRec.Body.String())
	}
	adminCookie := setupRec.Result().Cookies()[0]

	// Create a runner token via HTTP admin API.
	createReq := httptest.NewRequest(http.MethodPost, "/api/tokens", strings.NewReader(`{"label":"ci-agent","role":"runner","allow_bench":true,"ttl_hours":24}`))
	createReq.AddCookie(adminCookie)
	createRec := httptest.NewRecorder()
	protected.ServeHTTP(createRec, createReq)
	if createRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/tokens failed: %d %s", createRec.Code, createRec.Body.String())
	}
	var createResp struct {
		Token string    `json:"token"`
		Meta  TokenMeta `json:"meta"`
	}
	if err := json.Unmarshal(createRec.Body.Bytes(), &createResp); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(createResp.Token, "lw_tok_") || createResp.Meta.Role != RoleRunner || !createResp.Meta.AllowBench {
		t.Fatalf("unexpected token response: %+v", createResp)
	}

	// Runner token authenticates on /api/status and /llms.txt with RoleRunner in context.
	statusReq := httptest.NewRequest(http.MethodGet, "/llms.txt", nil)
	statusReq.RemoteAddr = "10.0.0.50:5555"
	statusReq.Header.Set("Authorization", "Bearer "+createResp.Token)
	statusRec := httptest.NewRecorder()
	protected.ServeHTTP(statusRec, statusReq)
	if statusRec.Code != http.StatusOK || !hadPrincipal || gotPrincipal.Role != RoleRunner || !gotPrincipal.AllowBench {
		t.Fatalf("expected RoleRunner principal on /llms.txt, code=%d had=%v principal=%+v", statusRec.Code, hadPrincipal, gotPrincipal)
	}

	// Bearer token cannot manage tokens (must be admin session).
	tokMgmtReq := httptest.NewRequest(http.MethodGet, "/api/tokens", nil)
	tokMgmtReq.RemoteAddr = "10.0.0.50:5555"
	tokMgmtReq.Header.Set("Authorization", "Bearer "+createResp.Token)
	tokMgmtRec := httptest.NewRecorder()
	protected.ServeHTTP(tokMgmtRec, tokMgmtReq)
	if tokMgmtRec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for bearer token accessing /api/tokens, got %d", tokMgmtRec.Code)
	}

	// Persistence across reload + metadata tracking.
	reloaded, err := NewManager(dir)
	if err != nil {
		t.Fatal(err)
	}
	listed := reloaded.ListTokens()
	if len(listed) != 1 || listed[0].LastIP != "10.0.0.50" || listed[0].LastUsedAt == nil {
		t.Fatalf("expected persisted token with last_ip=10.0.0.50, got %+v", listed)
	}

	// Expired token is rejected.
	expRaw, _, err := mgr.CreateToken("expired", RoleObserver, false, 15*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(30 * time.Millisecond)
	expReq := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	expReq.Header.Set("Authorization", "Bearer "+expRaw)
	expRec := httptest.NewRecorder()
	protected.ServeHTTP(expRec, expReq)
	if expRec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 for expired token, got %d", expRec.Code)
	}

	// Revoke token via admin API.
	delReq := httptest.NewRequest(http.MethodDelete, "/api/tokens/"+createResp.Meta.ID, nil)
	delReq.AddCookie(adminCookie)
	delRec := httptest.NewRecorder()
	protected.ServeHTTP(delRec, delReq)
	if delRec.Code != http.StatusOK {
		t.Fatalf("DELETE /api/tokens failed: %d %s", delRec.Code, delRec.Body.String())
	}
	afterRevoke := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	afterRevoke.Header.Set("Authorization", "Bearer "+createResp.Token)
	afterRevokeRec := httptest.NewRecorder()
	protected.ServeHTTP(afterRevokeRec, afterRevoke)
	if afterRevokeRec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 after revocation, got %d", afterRevokeRec.Code)
	}
}
