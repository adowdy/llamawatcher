//go:build windows

package gpu

import (
	"context"
	"encoding/binary"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

type windowsRegistryProvider struct{}

func init() {
	RegisterProvider(&windowsRegistryProvider{})
}

func (p *windowsRegistryProvider) Name() string { return "windows-registry" }

func (p *windowsRegistryProvider) Query(_ context.Context) (Snapshot, bool) {
	gpus := queryWindowsRegistryFallback()
	if len(gpus) == 0 {
		return Snapshot{UpdatedAt: time.Now()}, false
	}
	return Snapshot{
		Available: true,
		Provider:  p.Name(),
		GPUs:      gpus,
		UpdatedAt: time.Now(),
	}, true
}

var (
	advapi32           = syscall.NewLazyDLL("advapi32.dll")
	procRegOpenKeyExW  = advapi32.NewProc("RegOpenKeyExW")
	procRegEnumKeyExW  = advapi32.NewProc("RegEnumKeyExW")
	procRegQueryValExW = advapi32.NewProc("RegQueryValueExW")
	procRegCloseKey    = advapi32.NewProc("RegCloseKey")
)

const (
	hkeyLocalMachine = uintptr(0x80000002)
	keyRead          = 0x20019
	regSZ            = 1
	regBinary        = 3
	regDword         = 4
	regQword         = 11
)

// queryWindowsRegistryFallback reads 64-bit VRAM sizes (HardwareInformation.qwMemorySize) for display adapters
// from the Windows Display Class registry hive. This avoids the 4 GiB uint32 cap in WMI Win32_VideoController
// and provides accurate VRAM detection on Windows AMD Radeon / Intel Arc gaming PCs without amd-smi/xpu-smi.
func queryWindowsRegistryFallback() []GPUInfo {
	const classPath = `SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}`
	rootKey, err := regOpenKey(hkeyLocalMachine, classPath)
	if err != nil {
		return nil
	}
	defer regCloseKey(rootKey)

	var out []GPUInfo
	for idx := uint32(0); idx < 64; idx++ {
		subName, ok := regEnumKey(rootKey, idx)
		if !ok {
			break
		}
		if len(subName) != 4 || subName[0] < '0' || subName[0] > '9' {
			continue
		}
		subKey, serr := regOpenKey(rootKey, subName)
		if serr != nil {
			continue
		}
		desc := strings.TrimSpace(regReadString(subKey, "DriverDesc"))
		memBytes := regReadUint64(subKey, "HardwareInformation.qwMemorySize")
		if memBytes == 0 {
			memBytes = regReadUint64(subKey, "HardwareInformation.MemorySize")
		}
		regCloseKey(subKey)

		if desc == "" || memBytes == 0 {
			continue
		}
		vendor := inferGPUVendorFromName(desc)
		if vendor == "unknown" {
			continue
		}
		vramMiB := int(memBytes / (1024 * 1024))
		if vramMiB <= 0 {
			continue
		}
		out = append(out, GPUInfo{
			Index:          len(out),
			Name:           desc,
			Vendor:         vendor,
			MemoryTotalMiB: vramMiB,
		})
	}
	return out
}

func regOpenKey(parent uintptr, subPath string) (uintptr, error) {
	p, err := syscall.UTF16PtrFromString(subPath)
	if err != nil {
		return 0, err
	}
	var handle uintptr
	r1, _, _ := procRegOpenKeyExW.Call(parent, uintptr(unsafe.Pointer(p)), 0, keyRead, uintptr(unsafe.Pointer(&handle)))
	if r1 != 0 {
		return 0, syscall.Errno(r1)
	}
	return handle, nil
}

func regCloseKey(h uintptr) {
	if h != 0 {
		_, _, _ = procRegCloseKey.Call(h)
	}
}

func regEnumKey(h uintptr, index uint32) (string, bool) {
	buf := make([]uint16, 256)
	bufLen := uint32(len(buf))
	r1, _, _ := procRegEnumKeyExW.Call(
		h,
		uintptr(index),
		uintptr(unsafe.Pointer(&buf[0])),
		uintptr(unsafe.Pointer(&bufLen)),
		0, 0, 0, 0,
	)
	if r1 != 0 {
		return "", false
	}
	return syscall.UTF16ToString(buf[:bufLen]), true
}

func regReadString(h uintptr, name string) string {
	p, err := syscall.UTF16PtrFromString(name)
	if err != nil {
		return ""
	}
	var valType, dataLen uint32
	r1, _, _ := procRegQueryValExW.Call(h, uintptr(unsafe.Pointer(p)), 0, uintptr(unsafe.Pointer(&valType)), 0, uintptr(unsafe.Pointer(&dataLen)))
	if r1 != 0 || dataLen == 0 || valType != regSZ {
		return ""
	}
	buf := make([]uint16, (dataLen+1)/2)
	r1, _, _ = procRegQueryValExW.Call(h, uintptr(unsafe.Pointer(p)), 0, uintptr(unsafe.Pointer(&valType)), uintptr(unsafe.Pointer(&buf[0])), uintptr(unsafe.Pointer(&dataLen)))
	if r1 != 0 {
		return ""
	}
	return syscall.UTF16ToString(buf)
}

func regReadUint64(h uintptr, name string) uint64 {
	p, err := syscall.UTF16PtrFromString(name)
	if err != nil {
		return 0
	}
	var valType, dataLen uint32
	r1, _, _ := procRegQueryValExW.Call(h, uintptr(unsafe.Pointer(p)), 0, uintptr(unsafe.Pointer(&valType)), 0, uintptr(unsafe.Pointer(&dataLen)))
	if r1 != 0 || dataLen == 0 || dataLen > 64 {
		return 0
	}
	buf := make([]byte, dataLen)
	r1, _, _ = procRegQueryValExW.Call(h, uintptr(unsafe.Pointer(p)), 0, uintptr(unsafe.Pointer(&valType)), uintptr(unsafe.Pointer(&buf[0])), uintptr(unsafe.Pointer(&dataLen)))
	if r1 != 0 {
		return 0
	}
	switch {
	case (valType == regQword || valType == regBinary) && len(buf) >= 8:
		return binary.LittleEndian.Uint64(buf[:8])
	case (valType == regDword || valType == regBinary) && len(buf) >= 4:
		return uint64(binary.LittleEndian.Uint32(buf[:4]))
	default:
		return 0
	}
}
