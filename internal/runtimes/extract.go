package runtimes

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"
)

type archiveEntry struct {
	name   string
	isDir  bool
	isLink bool
	mode   os.FileMode
	open   func() (io.ReadCloser, error)
}

func extractArchive(archivePath, destDir, expectedBinary string, isCompanion bool) error {
	low := strings.ToLower(archivePath)
	switch {
	case strings.HasSuffix(low, ".zip"):
		return extractZipArchive(archivePath, destDir, expectedBinary, isCompanion)
	case strings.HasSuffix(low, ".tar.gz") || strings.HasSuffix(low, ".tgz"):
		return extractTarGzArchive(archivePath, destDir, expectedBinary, isCompanion)
	default:
		return fmt.Errorf("unsupported archive format: %s", filepath.Base(archivePath))
	}
}

func extractZipArchive(archivePath, destDir, expectedBinary string, isCompanion bool) error {
	zr, err := zip.OpenReader(archivePath)
	if err != nil {
		return fmt.Errorf("open zip %s: %w", filepath.Base(archivePath), err)
	}
	defer zr.Close()

	entries := make([]archiveEntry, 0, len(zr.File))
	for _, f := range zr.File {
		zf := f
		info := zf.FileInfo()
		entries = append(entries, archiveEntry{
			name:   zf.Name,
			isDir:  info.IsDir(),
			isLink: info.Mode()&os.ModeSymlink != 0,
			mode:   info.Mode(),
			open:   zf.Open,
		})
	}
	return writeExtractedEntries(entries, destDir, expectedBinary, isCompanion)
}

func extractTarGzArchive(archivePath, destDir, expectedBinary string, isCompanion bool) error {
	f, err := os.Open(archivePath)
	if err != nil {
		return err
	}
	defer f.Close()

	gz, err := gzip.NewReader(f)
	if err != nil {
		return fmt.Errorf("open gzip %s: %w", filepath.Base(archivePath), err)
	}
	defer gz.Close()

	// Collect headers in a first pass to compute strip prefix, then reopen for extraction.
	tr := tar.NewReader(gz)
	var names []string
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return fmt.Errorf("read tar %s: %w", filepath.Base(archivePath), err)
		}
		if hdr.Typeflag == tar.TypeDir || hdr.Typeflag == tar.TypeReg {
			names = append(names, hdr.Name)
		}
	}
	prefix := computeStripPrefix(names, expectedBinary, isCompanion)

	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return err
	}
	gz2, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gz2.Close()
	tr2 := tar.NewReader(gz2)

	for {
		hdr, err := tr2.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		if hdr.Typeflag == tar.TypeSymlink || hdr.Typeflag == tar.TypeLink {
			continue
		}
		if hdr.Typeflag != tar.TypeDir && hdr.Typeflag != tar.TypeReg {
			continue
		}
		rel, ok := mapArchiveRelPath(hdr.Name, prefix, expectedBinary, isCompanion)
		if !ok {
			continue
		}
		target, err := safeJoin(destDir, rel)
		if err != nil {
			return err
		}
		if hdr.Typeflag == tar.TypeDir {
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
			continue
		}
		if err := writeFileFromReader(target, tr2, normalizeFileMode(rel, os.FileMode(hdr.Mode))); err != nil {
			return err
		}
	}
	return nil
}

func writeExtractedEntries(entries []archiveEntry, destDir, expectedBinary string, isCompanion bool) error {
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		if !e.isLink {
			names = append(names, e.name)
		}
	}
	prefix := computeStripPrefix(names, expectedBinary, isCompanion)

	for _, e := range entries {
		if e.isLink {
			continue
		}
		rel, ok := mapArchiveRelPath(e.name, prefix, expectedBinary, isCompanion)
		if !ok {
			continue
		}
		target, err := safeJoin(destDir, rel)
		if err != nil {
			return err
		}
		if e.isDir {
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
			continue
		}
		rc, err := e.open()
		if err != nil {
			return err
		}
		werr := writeFileFromReader(target, rc, normalizeFileMode(rel, e.mode))
		_ = rc.Close()
		if werr != nil {
			return werr
		}
	}
	return nil
}

func computeStripPrefix(names []string, expectedBinary string, isCompanion bool) string {
	if !isCompanion && expectedBinary != "" {
		want := strings.ToLower(expectedBinary)
		for _, raw := range names {
			norm := cleanArchivePath(raw)
			if norm == "" {
				continue
			}
			if strings.EqualFold(path.Base(norm), want) {
				dir := path.Dir(norm)
				if dir == "." {
					return ""
				}
				// Full package archives (e.g. Basalt) place the binary in <root>/bin/<exe>
				// alongside sibling runtime files like <root>/serve/ and <root>/pyproject.toml.
				// Strip only <root>/ so bin/, serve/, pyproject.toml, and uv.lock stay intact.
				if path.Base(dir) == "bin" {
					parent := path.Dir(dir)
					parentPrefix := ""
					if parent != "." {
						parentPrefix = parent + "/"
					}
					if hasSiblingAppFiles(names, parentPrefix) {
						return parentPrefix
					}
				}
				return dir + "/"
			}
		}
	}

	// Fallback: strip single shared top-level directory if all entries share one.
	commonTop := ""
	for _, raw := range names {
		norm := cleanArchivePath(raw)
		if norm == "" {
			continue
		}
		top := strings.SplitN(norm, "/", 2)[0]
		if commonTop == "" {
			commonTop = top
		} else if commonTop != top {
			return ""
		}
	}
	if commonTop != "" {
		// Only strip if entries actually live inside commonTop/
		for _, raw := range names {
			if strings.Contains(cleanArchivePath(raw), "/") {
				return commonTop + "/"
			}
		}
	}
	return ""
}

func hasSiblingAppFiles(names []string, parentPrefix string) bool {
	for _, raw := range names {
		norm := cleanArchivePath(raw)
		if norm == "" {
			continue
		}
		if parentPrefix != "" {
			if !strings.HasPrefix(norm, parentPrefix) {
				continue
			}
			norm = strings.TrimPrefix(norm, parentPrefix)
		}
		if norm == "pyproject.toml" || norm == "uv.lock" || strings.HasPrefix(norm, "serve/") {
			return true
		}
	}
	return false
}

func mapArchiveRelPath(rawName, prefix, expectedBinary string, isCompanion bool) (string, bool) {
	norm := cleanArchivePath(rawName)
	if norm == "" {
		return "", false
	}
	if prefix != "" {
		if !strings.HasPrefix(norm, prefix) {
			if isCompanion && isSharedLibFile(norm) {
				// Flatten stray DLLs/SOs from companion archives into destDir.
				norm = path.Base(norm)
			} else {
				return "", false
			}
		} else {
			norm = strings.TrimPrefix(norm, prefix)
		}
	}
	if norm == "" || norm == "." {
		return "", false
	}
	if isCompanion {
		base := path.Base(norm)
		if expectedBinary != "" && strings.EqualFold(base, expectedBinary) {
			return "", false
		}
		if isSharedLibFile(base) {
			norm = base
		}
	}
	return norm, true
}

func cleanArchivePath(raw string) string {
	s := strings.ReplaceAll(strings.TrimSpace(raw), `\`, "/")
	s = strings.TrimPrefix(s, "./")
	s = strings.TrimLeft(s, "/")
	s = path.Clean(s)
	if s == "." || s == ".." || strings.HasPrefix(s, "../") {
		return ""
	}
	return s
}

func safeJoin(destDir, rel string) (string, error) {
	cleanDest := filepath.Clean(destDir)
	target := filepath.Clean(filepath.Join(cleanDest, filepath.FromSlash(rel)))
	if target != cleanDest && !strings.HasPrefix(target, cleanDest+string(filepath.Separator)) {
		return "", fmt.Errorf("archive entry escapes destination: %q", rel)
	}
	return target, nil
}

func isSharedLibFile(name string) bool {
	low := strings.ToLower(name)
	return strings.HasSuffix(low, ".dll") || strings.Contains(low, ".so") || strings.HasSuffix(low, ".dylib")
}

func normalizeFileMode(rel string, mode os.FileMode) os.FileMode {
	perm := mode.Perm()
	if perm == 0 {
		perm = 0o644
	}
	base := strings.ToLower(path.Base(rel))
	if !strings.Contains(base, ".") || isSharedLibFile(base) || strings.HasSuffix(base, ".exe") || strings.HasSuffix(base, ".sh") {
		perm |= 0o755
	}
	return perm
}

func writeFileFromReader(target string, r io.Reader, perm os.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return err
	}
	out, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, perm)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, r); err != nil {
		_ = out.Close()
		return err
	}
	return out.Close()
}
