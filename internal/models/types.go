package models

import "time"

// HFFileSpec describes a single downloadable file inside a Hugging Face repository.
type HFFileSpec struct {
	Path string `json:"path"`
	URL  string `json:"url"`
	Size int64  `json:"size"`
}

// HFModelEntry represents a logical model download (single .gguf/.basalt or grouped split shards).
type HFModelEntry struct {
	ID         string       `json:"id"`
	Name       string       `json:"name"`
	Engine     string       `json:"engine"` // llama.cpp | basalt
	Quant      string       `json:"quant,omitempty"`
	SizeBytes  int64        `json:"size_bytes"`
	ShardCount int          `json:"shard_count"`
	Files      []HFFileSpec `json:"files"`
}

// HFRepoListing holds browsable model entries and optional mmproj projectors for a Hugging Face repo.
type HFRepoListing struct {
	Repo        string         `json:"repo"`
	Revision    string         `json:"revision"`
	FilterFile  string         `json:"filter_file,omitempty"`
	Models      []HFModelEntry `json:"models"`
	MMProjFiles []HFFileSpec   `json:"mmproj_files,omitempty"`
	FetchedAt   time.Time      `json:"fetched_at"`
}

// LocalModel describes a downloaded model file (or grouped split-GGUF set) in any configured model library folder.
type LocalModel struct {
	RelPath      string    `json:"rel_path"`
	Path         string    `json:"path"`
	LibraryDir   string    `json:"library_dir,omitempty"`
	Name         string    `json:"name"`
	Engine       string    `json:"engine"` // llama.cpp | basalt | strata
	Quant        string    `json:"quant,omitempty"`
	ParamsB      float64   `json:"params_b,omitempty"`
	SizeBytes    int64     `json:"size_bytes"`
	ShardCount   int       `json:"shard_count"`
	ShardPaths   []string  `json:"shard_paths,omitempty"`
	PairedMMProj string    `json:"paired_mmproj,omitempty"`
	ModifiedAt   time.Time `json:"modified_at"`
}

// DownloadRequest initiates a resumable Hugging Face download into settings.ModelsDir.
type DownloadRequest struct {
	Repo       string   `json:"repo"`
	Revision   string   `json:"revision,omitempty"`
	Files      []string `json:"files"`
	MMProjFile string   `json:"mmproj_file,omitempty"`
}

// DownloadJob tracks an active or completed Hugging Face model download.
type DownloadJob struct {
	JobID           string    `json:"job_id"`
	Repo            string    `json:"repo"`
	Revision        string    `json:"revision"`
	Engine          string    `json:"engine"`
	Status          string    `json:"status"` // running | completed | failed | cancelled
	Phase           string    `json:"phase"`
	CurrentFile     string    `json:"current_file,omitempty"`
	FileIndex       int       `json:"file_index"`
	FileCount       int       `json:"file_count"`
	BytesDownloaded int64     `json:"bytes_downloaded"`
	BytesTotal      int64     `json:"bytes_total"`
	Percent         int       `json:"percent"`
	Resumed         bool      `json:"resumed"`
	PrimaryPath     string    `json:"primary_path,omitempty"`
	MMProjPath      string    `json:"mmproj_path,omitempty"`
	Error           string    `json:"error,omitempty"`
	StartedAt       time.Time `json:"started_at,omitempty"`
	CompletedAt     time.Time `json:"completed_at,omitempty"`
}
