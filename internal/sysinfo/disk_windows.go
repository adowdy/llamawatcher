//go:build windows

package sysinfo

import (
	"path/filepath"
	"strings"
	"syscall"
	"unsafe"
)

var (
	kernel32Disk          = syscall.NewLazyDLL("kernel32.dll")
	procGetDiskFreeSpaceW = kernel32Disk.NewProc("GetDiskFreeSpaceExW")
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
	// Walk up to an existing parent/volume root if target hasn't been created yet.
	cur := target
	for i := 0; i < 8; i++ {
		ptr, err := syscall.UTF16PtrFromString(cur)
		if err != nil {
			return 0
		}
		var freeBytesAvailable, totalBytes, totalFree uint64
		r1, _, _ := procGetDiskFreeSpaceW.Call(
			uintptr(unsafe.Pointer(ptr)),
			uintptr(unsafe.Pointer(&freeBytesAvailable)),
			uintptr(unsafe.Pointer(&totalBytes)),
			uintptr(unsafe.Pointer(&totalFree)),
		)
		if r1 != 0 {
			return freeBytesAvailable
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	return 0
}
