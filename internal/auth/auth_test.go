package auth

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestLoopbackSetupLoginChangePasswordAndRateLimit(t *testing.T) {
	dir := t.TempDir()
	mgr, err := NewManager(dir)
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	if !mgr.SetupRequired() {
		t.Fatal("expected SetupRequired()=true on fresh data dir")
	}

	protected := mgr.Middleware(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))

	// 1. Unauthenticated /api/status must fail closed (401) even during setup.
	req := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	req.RemoteAddr = "127.0.0.1:4321"
	rec := httptest.NewRecorder()
	protected.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 when unauthenticated, got %d", rec.Code)
	}

	// 2. Remote (non-loopback) client CANNOT complete setup (even with spoofed X-Forwarded-For).
	remoteSetup := httptest.NewRequest(http.MethodPost, "/api/auth/setup", strings.NewReader(`{"username":"admin","password":"AttackerPassword123"}`))
	remoteSetup.RemoteAddr = "100.92.114.20:51234"
	remoteSetup.Header.Set("X-Forwarded-For", "127.0.0.1")
	remoteRec := httptest.NewRecorder()
	protected.ServeHTTP(remoteRec, remoteSetup)
	if remoteRec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for remote setup attempt, got %d", remoteRec.Code)
	}
	if !mgr.SetupRequired() {
		t.Fatal("remote setup attempt must not complete setup")
	}

	// 3. Remote /api/auth/status reports setup_required=true, setup_allowed=false.
	stRemote := httptest.NewRequest(http.MethodGet, "/api/auth/status", nil)
	stRemote.RemoteAddr = "192.168.0.55:4444"
	stRemoteRec := httptest.NewRecorder()
	protected.ServeHTTP(stRemoteRec, stRemote)
	var stBody map[string]any
	_ = json.Unmarshal(stRemoteRec.Body.Bytes(), &stBody)
	if stBody["setup_required"] != true || stBody["setup_allowed"] != false {
		t.Fatalf("unexpected remote auth status: %+v", stBody)
	}

	// 4. Loopback client completes setup and receives HttpOnly session cookie.
	localSetup := httptest.NewRequest(http.MethodPost, "/api/auth/setup", strings.NewReader(`{"username":"admin","password":"InitialStrongPassword!"}`))
	localSetup.RemoteAddr = "127.0.0.1:51234"
	localRec := httptest.NewRecorder()
	protected.ServeHTTP(localRec, localSetup)
	if localRec.Code != http.StatusOK {
		t.Fatalf("expected 200 for loopback setup, got %d (%s)", localRec.Code, localRec.Body.String())
	}
	cookies := localRec.Result().Cookies()
	if len(cookies) == 0 || !cookies[0].HttpOnly {
		t.Fatalf("expected HttpOnly session cookie, got %+v", cookies)
	}
	cookie := cookies[0]

	// 5. Setup endpoint is permanently locked after completion (even from loopback).
	replaySetup := httptest.NewRequest(http.MethodPost, "/api/auth/setup", strings.NewReader(`{"username":"admin","password":"AnotherPassword123"}`))
	replaySetup.RemoteAddr = "127.0.0.1:51234"
	replayRec := httptest.NewRecorder()
	protected.ServeHTTP(replayRec, replaySetup)
	if replayRec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 on second setup call, got %d", replayRec.Code)
	}

	// 6. Authenticated /api/status succeeds with setup cookie.
	okReq := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	okReq.AddCookie(cookie)
	okRec := httptest.NewRecorder()
	protected.ServeHTTP(okRec, okReq)
	if okRec.Code != http.StatusOK {
		t.Fatalf("expected 200 with cookie, got %d", okRec.Code)
	}

	// 7. Brute-force rate limit triggers 429 after 5 bad attempts.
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

	// 8. Change password invalidates old cookie and persists across manager restart.
	chgBody, _ := json.Marshal(map[string]string{
		"current_password": "InitialStrongPassword!",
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

	staleReq := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	staleReq.AddCookie(cookie)
	staleRec := httptest.NewRecorder()
	protected.ServeHTTP(staleRec, staleReq)
	if staleRec.Code != http.StatusUnauthorized {
		t.Fatalf("expected old cookie to be invalidated, got %d", staleRec.Code)
	}

	mgr2, err := NewManager(dir)
	if err != nil || mgr2.SetupRequired() {
		t.Fatalf("expected existing auth reload with setupRequired=false, got err=%v setup=%v", err, mgr2.SetupRequired())
	}
	protected2 := mgr2.Middleware(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) }))
	persistReq := httptest.NewRequest(http.MethodGet, "/api/status", nil)
	persistReq.AddCookie(newCookie)
	persistRec := httptest.NewRecorder()
	protected2.ServeHTTP(persistRec, persistReq)
	if persistRec.Code != http.StatusOK {
		t.Fatalf("expected persisted session after restart, got %d", persistRec.Code)
	}

	// 9. ResetPassword returns cleanly to setup_required=true.
	if err := mgr2.ResetPassword(); err != nil {
		t.Fatalf("ResetPassword: %v", err)
	}
	if !mgr2.SetupRequired() {
		t.Fatal("expected SetupRequired()=true after ResetPassword")
	}
}
