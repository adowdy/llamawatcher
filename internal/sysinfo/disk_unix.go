//go:build !windows

package sysinfo

import (
	"path/filepath"
	"strings"
	"syscall"
)

// FreeDiskBytes returns the available free bytes on the filesystem hosting dir (0 if unavailable).
func FreeDiskBytes(dir string) uint64 {
	target := strings.TrimSpace(dir)
	if target == "" {
		return 0
	}
	if abs, err := filepath.Abs(target); err == nil {
		target = abs
	}
	cur := target
	for i := 0; i < 8; i++ {
		var st syscall.Statfs_t
		if err := syscall.Statfs(cur, &st); err == nil {
			return uint64(st.Bavail) * uint64(st.Bsize)
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	return 0
}
