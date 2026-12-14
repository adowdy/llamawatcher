package auth

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestBootstrapLoginChangePasswordAndRateLimit(t *testing.T) {
	dir := t.TempDir()
	mgr, tempPwd, err := NewManager(dir)
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	if len(tempPwd) < 16 {
		t.Fatalf("expected generated temp password, got %q", tempPwd)
	}

	protected := mgr.Middleware(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))

	// 1. Unauthenticated /api/status must fail closed (401).
	req := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	rec := httptest.NewRecorder()
	protected.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 when unauthenticated, got %d", rec.Code)
	}

	// 2. Root HTML page remains reachable so login UI loads.
	reqRoot := httptest.NewRequest(http.MethodGet, "/", nil)
	recRoot := httptest.NewRecorder()
	protected.ServeHTTP(recRoot, reqRoot)
	if recRoot.Code != http.StatusOK {
		t.Fatalf("expected 200 for /, got %d", recRoot.Code)
	}
	if recRoot.Header().Get("X-Frame-Options") != "DENY" {
		t.Fatalf("expected X-Frame-Options DENY")
	}

	// 3. Brute-force rate limit triggers 429 after 5 bad attempts.
	for i := 0; i < 5; i++ {
		badReq := httptest.NewRequest(http.MethodPost, "/api/auth/login", strings.NewReader(`{"username":"admin","password":"wrong"}`))
		badReq.RemoteAddr = "10.0.0.5:1234"
		badRec := httptest.NewRecorder()
		protected.ServeHTTP(badRec, badReq)
		if badRec.Code != http.StatusUnauthorized {
			t.Fatalf("attempt %d: expected 401, got %d", i+1, badRec.Code)
		}
	}
	lockReq := httptest.NewRequest(http.MethodPost, "/api/auth/login", strings.NewReader(`{"username":"admin","password":"wrong"}`))
	lockReq.RemoteAddr = "10.0.0.5:1234"
	lockRec := httptest.NewRecorder()
	protected.ServeHTTP(lockRec, lockReq)
	if lockRec.Code != http.StatusTooManyRequests {
		t.Fatalf("expected 429 on 6th bad attempt, got %d", lockRec.Code)
	}

	// 4. Valid login from another IP sets HttpOnly session cookie & must_change_password=true.
	loginBody, _ := json.Marshal(map[string]string{"username": "admin", "password": tempPwd})
	loginReq := httptest.NewRequest(http.MethodPost, "/api/auth/login", bytes.NewReader(loginBody))
	loginReq.RemoteAddr = "192.168.0.22:5555"
	loginRec := httptest.NewRecorder()
	protected.ServeHTTP(loginRec, loginReq)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("expected 200 login, got %d (%s)", loginRec.Code, loginRec.Body.String())
	}
	cookies := loginRec.Result().Cookies()
	if len(cookies) == 0 || !cookies[0].HttpOnly {
		t.Fatalf("expected HttpOnly session cookie, got %+v", cookies)
	}
	cookie := cookies[0]

	// 5. Authenticated /api/status succeeds.
	okReq := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	okReq.AddCookie(cookie)
	okRec := httptest.NewRecorder()
	protected.ServeHTTP(okRec, okReq)
	if okRec.Code != http.StatusOK {
		t.Fatalf("expected 200 with cookie, got %d", okRec.Code)
	}

	// 6. Change password invalidates old cookie and issues a fresh one.
	chgBody, _ := json.Marshal(map[string]string{
		"current_password": tempPwd,
		"new_password":     "MySuperStrongPass99!",
	})
	chgReq := httptest.NewRequest(http.MethodPost, "/api/auth/change-password", bytes.NewReader(chgBody))
	chgReq.AddCookie(cookie)
	chgRec := httptest.NewRecorder()
	protected.ServeHTTP(chgRec, chgReq)
	if chgRec.Code != http.StatusOK {
		t.Fatalf("change-password failed: %d %s", chgRec.Code, chgRec.Body.String())
	}
	newCookie := chgRec.Result().Cookies()[0]

	// Old cookie should be rejected.
	staleReq := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	staleReq.AddCookie(cookie)
	staleRec := httptest.NewRecorder()
	protected.ServeHTTP(staleRec, staleReq)
	if staleRec.Code != http.StatusUnauthorized {
		t.Fatalf("expected old cookie to be invalidated, got %d", staleRec.Code)
	}

	// New cookie works and survives manager restart.
	mgr2, temp2, err := NewManager(dir)
	if err != nil || temp2 != "" {
		t.Fatalf("expected existing auth reload without temp pwd, got err=%v temp=%q", err, temp2)
	}
	protected2 := mgr2.Middleware(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) }))
	persistReq := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	persistReq.AddCookie(newCookie)
	persistRec := httptest.NewRecorder()
	protected2.ServeHTTP(persistRec, persistReq)
	if persistRec.Code != http.StatusOK {
		t.Fatalf("expected persisted session after restart, got %d", persistRec.Code)
	}
}
