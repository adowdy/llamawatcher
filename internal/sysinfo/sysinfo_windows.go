//go:build windows

package sysinfo

import (
	"math"
	"sync"
	"syscall"
	"unsafe"
)

var (
	kernel32                          = syscall.NewLazyDLL("kernel32.dll")
	procGlobalMemoryStatusEx          = kernel32.NewProc("GlobalMemoryStatusEx")
	procGetSystemTimes                = kernel32.NewProc("GetSystemTimes")
	procGetLogicalProcessorInfo       = kernel32.NewProc("GetLogicalProcessorInformation")
)

const relationProcessorCore = 0

type sysLogicalProcInfo struct {
	ProcessorMask uintptr
	Relationship  uint32
	_             uint32
	Reserved      [2]uint64
}

func queryPhysicalCoresWindows() int {
	var retLen uint32
	_, _, _ = procGetLogicalProcessorInfo.Call(0, uintptr(unsafe.Pointer(&retLen)))
	if retLen == 0 {
		return 0
	}
	elemSize := uint32(unsafe.Sizeof(sysLogicalProcInfo{}))
	if elemSize == 0 || retLen < elemSize {
		return 0
	}
	buf := make([]sysLogicalProcInfo, (retLen+elemSize-1)/elemSize)
	r1, _, _ := procGetLogicalProcessorInfo.Call(
		uintptr(unsafe.Pointer(&buf[0])),
		uintptr(unsafe.Pointer(&retLen)),
	)
	if r1 == 0 {
		return 0
	}
	count := int(retLen / elemSize)
	cores := 0
	for i := 0; i < count && i < len(buf); i++ {
		if buf[i].Relationship == relationProcessorCore {
			cores++
		}
	}
	return cores
}

type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

type fileTime struct {
	LowDateTime  uint32
	HighDateTime uint32
}

func ftToUint64(ft fileTime) uint64 {
	return (uint64(ft.HighDateTime) << 32) | uint64(ft.LowDateTime)
}

var (
	cpuMu     sync.Mutex
	hasPrev   bool
	prevIdle  uint64
	prevTotal uint64
)

func queryPlatform() Snapshot {
	var snap Snapshot

	var mem memoryStatusEx
	mem.Length = uint32(unsafe.Sizeof(mem))
	if r1, _, err := procGlobalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&mem))); r1 != 0 {
		snap.MemTotalMiB = mem.TotalPhys / (1024 * 1024)
		usedBytes := mem.TotalPhys - mem.AvailPhys
		snap.MemUsedMiB = usedBytes / (1024 * 1024)
		snap.Available = true
	} else {
		snap.Error = err.Error()
	}

	var idleFT, kernelFT, userFT fileTime
	if r1, _, _ := procGetSystemTimes.Call(
		uintptr(unsafe.Pointer(&idleFT)),
		uintptr(unsafe.Pointer(&kernelFT)),
		uintptr(unsafe.Pointer(&userFT)),
	); r1 != 0 {
		idle := ftToUint64(idleFT)
		total := ftToUint64(kernelFT) + ftToUint64(userFT)

		cpuMu.Lock()
		if hasPrev && total > prevTotal {
			dTotal := total - prevTotal
			dIdle := idle - prevIdle
			if dIdle <= dTotal {
				pct := float64(dTotal-dIdle) / float64(dTotal) * 100.0
				snap.CPUPercent = math.Round(pct*10) / 10
			}
		}
		prevIdle = idle
		prevTotal = total
		hasPrev = true
		cpuMu.Unlock()
		snap.Available = true
	}

	snap.PhysicalCores = queryPhysicalCoresWindows()
	return snap
}
