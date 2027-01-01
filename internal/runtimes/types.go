package runtimes

import (
	"context"
	"net/http"
	"time"
)

// DetectedGPU represents a single GPU adapter discovered on the host.
type DetectedGPU struct {
	Name          string `json:"name"`
	Vendor        string `json:"vendor"` // nvidia | amd | intel | apple | unknown
	Discrete      bool   `json:"discrete"`
	DriverVersion string `json:"driver_version,omitempty"`
}

// HardwareProfile summarizes host OS/arch and detected GPU/CUDA capabilities.
type HardwareProfile struct {
	OS            string        `json:"os"`
	Arch          string        `json:"arch"`
	PrimaryVendor string        `json:"primary_vendor"` // nvidia | amd | intel | apple | cpu
	PrimaryGPU    string        `json:"primary_gpu"`
	GPUs          []DetectedGPU `json:"gpus"`
	DriverVersion string        `json:"driver_version,omitempty"`
	CUDAVersion   string        `json:"cuda_version,omitempty"`
	CUDAMajor     int           `json:"cuda_major,omitempty"`
	CUDAMinor     int           `json:"cuda_minor,omitempty"`
	HasBlackwell  bool          `json:"has_blackwell"`
}

// ReleaseAsset describes a downloadable GitHub release archive.
type ReleaseAsset struct {
	Name string `json:"name"`
	URL  string `json:"url"`
	Size int64  `json:"size"`
}

// RuntimeVariant describes one installable runtime build option for the host platform.
type RuntimeVariant struct {
	ID               string         `json:"id"`
	Engine           string         `json:"engine"`
	Tag              string         `json:"tag"`
	Label            string         `json:"label"`
	Backend          string         `json:"backend"` // cuda | vulkan | rocm | metal | sycl | openvino | cpu
	CUDAVersion      string         `json:"cuda_version,omitempty"`
	Recommended      bool           `json:"recommended"`
	RecommendReason  string         `json:"recommend_reason,omitempty"`
	InstallDirName   string         `json:"install_dir_name"`
	PrimaryAsset     ReleaseAsset   `json:"primary_asset"`
	CompanionAssets  []ReleaseAsset `json:"companion_assets,omitempty"`
	TotalSize        int64          `json:"total_size"`
	AlreadyInstalled bool           `json:"already_installed"`
	InstalledPath    string         `json:"installed_path,omitempty"`
}

// ReleaseCatalog holds upstream release variants tailored to the detected host hardware.
type ReleaseCatalog struct {
	Engine        string           `json:"engine"`
	Repo          string           `json:"repo"`
	Tag           string           `json:"tag"`
	PublishedAt   string           `json:"published_at,omitempty"`
	ReleaseURL    string           `json:"release_url,omitempty"`
	Hardware      HardwareProfile  `json:"hardware"`
	Variants      []RuntimeVariant `json:"variants"`
	RecommendedID string           `json:"recommended_id,omitempty"`
	FetchedAt     time.Time        `json:"fetched_at"`
	Error         string           `json:"error,omitempty"`
}

// RuntimeManifest is written as .llamawatcher-runtime.json inside managed runtime directories.
type RuntimeManifest struct {
	Engine       string    `json:"engine"`
	Tag          string    `json:"tag"`
	VariantID    string    `json:"variant_id"`
	Backend      string    `json:"backend"`
	CUDAVersion  string    `json:"cuda_version,omitempty"`
	Label        string    `json:"label,omitempty"`
	PrimaryAsset string    `json:"primary_asset"`
	Companions   []string  `json:"companions,omitempty"`
	InstalledAt  time.Time `json:"installed_at"`
}

// InstalledRuntime describes one runtime folder discovered under settings.RuntimesDir.
type InstalledRuntime struct {
	ID          string    `json:"id"`
	Engine      string    `json:"engine"`
	Path        string    `json:"path"`
	BinaryPath  string    `json:"binary_path"`
	BinaryName  string    `json:"binary_name"`
	Tag         string    `json:"tag,omitempty"`
	VariantID   string    `json:"variant_id,omitempty"`
	Label       string    `json:"label,omitempty"`
	Backend     string    `json:"backend,omitempty"`
	CUDAVersion string    `json:"cuda_version,omitempty"`
	Companions  []string  `json:"companions,omitempty"`
	InstalledAt time.Time `json:"installed_at,omitempty"`
	Managed     bool      `json:"managed"`
	SizeBytes   int64     `json:"size_bytes"`
}

// InstallJob tracks an active or recent runtime download & installation.
type InstallJob struct {
	JobID           string    `json:"job_id"`
	Engine          string    `json:"engine"`
	Tag             string    `json:"tag"`
	VariantID       string    `json:"variant_id"`
	Label           string    `json:"label"`
	Status          string    `json:"status"` // idle | running | completed | failed | cancelled
	Phase           string    `json:"phase"`
	CurrentFile     string    `json:"current_file,omitempty"`
	FileIndex       int       `json:"file_index"`
	FileCount       int       `json:"file_count"`
	BytesDownloaded int64     `json:"bytes_downloaded"`
	BytesTotal      int64     `json:"bytes_total"`
	Percent         int       `json:"percent"`
	InstalledPath   string    `json:"installed_path,omitempty"`
	Error           string    `json:"error,omitempty"`
	StartedAt       time.Time `json:"started_at,omitempty"`
	CompletedAt     time.Time `json:"completed_at,omitempty"`
}

// RuntimeProvider fetches upstream release catalogs for a specific engine.
type RuntimeProvider interface {
	EngineID() string
	FetchCatalog(ctx context.Context, client *http.Client, hw HardwareProfile) (*ReleaseCatalog, error)
}
