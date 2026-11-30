// The durable two-expert workflow's run settings, dataset inventory and
// resource review. Ported from the Python training_workflow.py and checked
// equal to it before it was removed (docs/training-history.md).
#pragma once

#include "server/json.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace yue2::training {

namespace json = server::json;

// Validated settings for a run request, with the request's recipe pinned:
// the object training_workflow.py's settings() returns. Throws
// std::invalid_argument with the same messages.
json::Value settings(const json::Value & request);

// Whether a run trains on top of the frozen instrumental companion adapter
// (runtime models.companion). The default is yes; a request's
// "companion":"none" trains the style against the bare base. Settings record
// only the non-default choice, so every earlier run keeps its identity.
bool trains_with_companion(const json::Value & options);

// The runtime's models as a run of these settings uses them: without the
// companion when the run trains without it.
json::Value run_models(const json::Value & models, const json::Value & options);

// Rows of a prepared training dataset (data/dataset.json) that are eligible.
std::vector<json::Value> eligible_rows(const json::Value & dataset);

// Peak AR host RAM and teacher-cache disk, in GiB.
json::Value ar_resource_estimate(const std::vector<json::Value> & eligible, const json::Value & options,
                                 const std::string & device, std::uint64_t model_bytes = 0);
double checkpoint_allowance(const json::Value & options, int experts = 2);
long long conditioning_bytes(const std::vector<json::Value> & eligible, const std::string & storage,
                             const std::string & evaluation_scope);

// Workflow.check_disk(): the disk a run still needs before training, given
// what it already holds: the teacher cache until AR selection, then the larger
// of the remaining teacher and conditioning bytes, plus checkpoints for the
// experts still to fit.
double remaining_disk_bytes(const std::vector<json::Value> & eligible, const json::Value & options, bool ar_done,
                            long long teacher_present, bool conditioning_complete, long long conditioning_present,
                            const std::vector<json::Value> * ar = nullptr);

// Base weights the NAR fitter and the conditioning-only AR model load.
struct ExpertBytes { std::uint64_t nar = 0, ar = 0; };
ExpertBytes expert_bytes(const std::filesystem::path & base);
// The teacher estimates use the AR rows when given: a lyrics run's AR trains
// on song starts, while NAR conditioning keeps every window.
json::Value storage_options(const std::vector<json::Value> & eligible, const json::Value & options, const ExpertBytes & experts,
                            const std::vector<json::Value> * ar = nullptr);

// Whether a run prepares vocal recordings with their lyrics ("lyrics": true,
// which requires "companion": "none"). Recorded only when true.
bool trains_lyrics(const json::Value & options);

// A recording's lyrics sidecar: song.wav -> song.lyrics.txt.
std::filesystem::path lyrics_sidecar(const std::filesystem::path & audio);

// Recordings with TXT captions in a dataset folder, hashed and split into
// train and recording-level validation holdouts. With lyrics, a recording
// whose lyrics sidecar holds text also records it (lyrics, lyrics_path,
// lyrics_sha256); the rest are instrumental and their rows are unchanged.
// A recording shorter than the window has no window to train. With
// `skipped` it no longer fails the inventory: when `keep_short` (the run
// trains AR on song starts) it stays as a row marked "short", which trains
// AR on the whole recording and is never held out; otherwise it goes into
// `skipped` with why. Without `skipped`, one fails the inventory as before.
json::Value inventory(const std::filesystem::path & folder, long long window_seconds, long long seed, bool lyrics = false,
                      bool keep_short = false, std::vector<json::Value> * skipped = nullptr);

// The AR rows of a prepared run: data/ar-dataset.json for a lyrics run,
// otherwise the same eligible rows as data/dataset.json.
std::vector<json::Value> ar_eligible_rows(const std::filesystem::path & data_folder, const std::vector<json::Value> & eligible);

// What preparation records for dataset review, from a prepared run folder
// (request.json, runtime.json, data/dataset.json). Free disk is left out.
json::Value review(const std::filesystem::path & run);

// Supported recipes and storage modes, for downstream trainers. With a
// training runtime, also whether its native tools support each mode.
json::Value capabilities(const std::optional<std::filesystem::path> & runtime);

// The encoding of a base's projections: bf16, f16, f32, q4_k_m, q5_k_m or q8_0.
std::string base_encoding(const std::filesystem::path & base);

// SHA-256 of an executable and every shared library beside it, plus the
// precision environment: an unchanged executable can load a new GGML.
json::Value runtime_identity(const std::filesystem::path & executable);

// Files of a folder in Python's sorted(Path.iterdir()) order: case-folded on
// Windows, by code point elsewhere.
std::vector<std::filesystem::path> sorted_entries(const std::filesystem::path & folder);

} // namespace yue2::training
