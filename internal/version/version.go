// Package version holds build-time identity stamped in by CI via -ldflags -X.
package version

import "time"

// Stamped at release build time:
//
//	-X github.com/adowdy/llamawatcher/internal/version.Version=<tag>
//	-X github.com/adowdy/llamawatcher/internal/version.Commit=<sha>
//	-X github.com/adowdy/llamawatcher/internal/version.BuiltAt=<RFC3339 UTC>
//
// A plain `go build` leaves them empty, which marks the binary as a dev build
// that never self-updates.
var (
	Version = ""
	Commit  = ""
	BuiltAt = ""
)

// Repo is the GitHub "owner/name" the updater pulls releases from.
const Repo = "adowdy/llamawatcher"

// IsRelease reports whether this binary was stamped by the release pipeline.
func IsRelease() bool { return Commit != "" }

// Short returns a 7-char commit or "dev".
func Short() string {
	if Commit == "" {
		return "dev"
	}
	if len(Commit) > 7 {
		return Commit[:7]
	}
	return Commit
}

// Display returns the stamped release version tag when available, else Short().
func Display() string {
	if Version != "" {
		return Version
	}
	return Short()
}

// BuiltTime parses BuiltAt; the zero time means unknown.
func BuiltTime() time.Time {
	t, err := time.Parse(time.RFC3339, BuiltAt)
	if err != nil {
		return time.Time{}
	}
	return t
}

// String is a human-readable one-liner for logs and `llamawatcher version`.
func String() string {
	if !IsRelease() {
		return "dev (unstamped build)"
	}
	if Version != "" {
		return Version + " (" + Short() + ", built " + BuiltAt + ")"
	}
	return Short() + " (built " + BuiltAt + ")"
}
