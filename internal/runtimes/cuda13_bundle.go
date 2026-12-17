package runtimes

import (
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

var requiredCUDA13DLLs = []string{
	"cublas64_13.dll",
	"cublasLt64_13.dll",
	"cudart64_13.dll",
}

func isWindowsZipAsset(name string) bool {
	low := strings.ToLower(strings.TrimSpace(name))
	return strings.HasSuffix(low, ".zip") && strings.Contains(low, "win")
}

func fileExistsNonDir(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

func hasAllCUDA13DLLs(dir string) bool {
	for _, dll := range requiredCUDA13DLLs {
		if !fileExistsNonDir(filepath.Join(dir, dll)) {
			return false
		}
	}
	return true
}

func findLocalCUDA13DLLDir(searchDirs []string) string {
	candidates := make([]string, 0, len(searchDirs)+4)
	for _, d := range searchDirs {
		if strings.TrimSpace(d) != "" {
			candidates = append(candidates, d)
		}
	}
	if runtime.GOOS == "windows" {
		if progFiles := strings.TrimSpace(os.Getenv("ProgramFiles")); progFiles != "" {
			cudaBase := filepath.Join(progFiles, "NVIDIA GPU Computing Toolkit", "CUDA")
			if matches, err := filepath.Glob(filepath.Join(cudaBase, "v13.*", "bin", "x64")); err == nil {
				candidates = append(candidates, matches...)
			}
			if matches, err := filepath.Glob(filepath.Join(cudaBase, "v13.*", "bin")); err == nil {
				candidates = append(candidates, matches...)
			}
		}
	}
	for _, dir := range candidates {
		if fileExistsNonDir(filepath.Join(dir, "cublasLt64_13.dll")) && fileExistsNonDir(filepath.Join(dir, "cublas64_13.dll")) {
			return dir
		}
	}
	return ""
}

func copyCUDA13DLLs(srcDir, dstDir string) ([]string, error) {
	if strings.TrimSpace(srcDir) == "" || strings.TrimSpace(dstDir) == "" {
		return nil, nil
	}
	var copied []string
	for _, dll := range requiredCUDA13DLLs {
		srcPath := filepath.Join(srcDir, dll)
		if !fileExistsNonDir(srcPath) {
			continue
		}
		dstPath := filepath.Join(dstDir, dll)
		if fileExistsNonDir(dstPath) {
			continue
		}
		if err := copySingleFile(srcPath, dstPath); err != nil {
			return copied, err
		}
		copied = append(copied, dll)
	}
	return copied, nil
}

func copySingleFile(srcPath, dstPath string) error {
	in, err := os.Open(srcPath)
	if err != nil {
		return err
	}
	defer in.Close()

	out, err := os.OpenFile(dstPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		_ = os.Remove(dstPath)
		return err
	}
	return out.Close()
}

func findCUDA13CompanionFromCatalog(cat *ReleaseCatalog) (ReleaseAsset, string, bool) {
	if cat == nil {
		return ReleaseAsset{}, "", false
	}
	var (
		bestAsset ReleaseAsset
		bestVer   string
		found     bool
	)
	for _, v := range cat.Variants {
		if v.Backend != "cuda" || !strings.HasPrefix(v.CUDAVersion, "13.") {
			continue
		}
		for _, comp := range v.CompanionAssets {
			if strings.Contains(strings.ToLower(comp.Name), "cudart") {
				if !found || compareCUDA(v.CUDAVersion, bestVer) > 0 {
					bestAsset = comp
					bestVer = v.CUDAVersion
					found = true
				}
				break
			}
		}
	}
	return bestAsset, bestVer, found
}

func findUVExecutable() string {
	if p, err := exec.LookPath("uv"); err == nil && p != "" {
		return p
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		for _, cand := range []string{
			filepath.Join(home, ".local", "bin", "uv.exe"),
			filepath.Join(home, ".local", "bin", "uv"),
			filepath.Join(home, ".cargo", "bin", "uv.exe"),
			filepath.Join(home, ".cargo", "bin", "uv"),
		} {
			if fileExistsNonDir(cand) {
				return cand
			}
		}
	}
	if local := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); local != "" {
		cand := filepath.Join(local, "Microsoft", "WinGet", "Links", "uv.exe")
		if fileExistsNonDir(cand) {
			return cand
		}
	}
	return ""
}
