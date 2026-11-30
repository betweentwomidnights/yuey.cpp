# Local style training (draft)

Open `/training` in the yuey web UI. A named run prepares and reviews a dataset,
learns the AR style adapter, freezes its validation-selected checkpoint, prepares
matched NAR conditioning, and calibrates the NAR adapter. Publication combines
the pair into one style entry with a caption pool. Planning remains base/common.

This is an instrumental training workflow, and it is entirely native: GGML does
all model computation, and `yue2-train-run` coordinates manifests, provenance
and processes. Training needs no Python. The optional PyTorch encoder remains
a developer-only numerical oracle.

By default a style trains on top of the frozen instrumental companion
(`yue2-instrumental-cot-full-v1.0-F16-LoRA.gguf`) and renders only instrumental
requests. A run can instead train without it; see
[instrumental companion](#instrumental-companion).

## Setup

Build the normal tools, or unpack a standalone Windows package, which carries
them but downloads no models. Inference works without training set up.

```powershell
build/bin/Release/yue2-train-run setup --bin build/bin/Release --models-dir models --out training-runtime.json
build/bin/Release/yue2-server --models-dir models --training-config training-runtime.json
```

For an unpacked standalone package, use `--bin .`. Setup requires a generation
base (BF16 or Q4_K_M), the folded F16 VAE, v9 semantic tokenizer, SheetSage2
transcriber, Qwen text tokenizer and instrumental companion. `--base-encoding
auto` (the default) trains on BF16 when it is installed and on Q4_K_M
otherwise; `bf16` or `q4_k_m` chooses. See [quantized base](#quantized-base). `training-runtime.json` records
absolute paths, the device, the native tools' folder, the managed run root and
the model publication folder. Use that same models folder as the inference
adapter folder. The server starts `yue2-train-run workflow` for each run.

A training config written by `setup_training.py` still works: the server
ignores its `python` entry, and a run keeps the `workspace` its job recorded.
A run the Python workflow started resumes natively (see
[native workflow](#native-workflow)).
Model/runtime paths are installation settings; the browser cannot override them.
VAE encoding follows `device` by default. Optional `vae_device`, `vae_binary`
and `vae_core_frames` settings select an independent installed backend/tool and
tile profile. CUDA and Vulkan encoding have been checked on the laptop; Metal
uses the same GGML graph but awaits testing on Apple hardware. See the
[native encoder validation](training-history.md#native-vae-encoder-2026-10-27).

The tested machine has an RTX 5070 Laptop GPU with 8 GB VRAM and **64 GB host
RAM**. Recipes 1–3 hold every AR teacher distribution in host RAM (about
15.5 GiB working set and 22.5 GiB private on the 157-window Koan corpus).
Recipe 4 streams them from disk instead: about 3.1 GiB working set on the same
corpus, independent of the number of windows, plus about 94 MiB of disk per
30-second training window. Dataset review shows both estimates. Full-corpus training
diagnostics can dominate a run; new UI jobs validate all heldout recordings and
any retention examples by default. CUDA is the measured GPU training backend.
Use one inference server per device; unrelated servers/applications are outside
this server's device reservation.

Unload models in other applications before starting training on an 8 GB card.
On Windows, a trainer started under GPU memory pressure can stay slow even
after the other model unloads. In the local 30-second LoRA test, updates took
about 86 seconds with 170 MiB reported as shared GPU memory; a fresh trainer
after unloading the competing model used the normal 74 MiB shared allocation
and returned to 3.6-second updates. Use **Stop**, wait for its checkpoint, then
**Resume** after freeing GPU memory. See the [recovery measurements](training-history.md#windows-gpu-residency-slowdown-2026-10-27).
AR progress distinguishes teacher preparation, initial/checkpoint evaluation
and updates, and reports the most recent update duration. Startup and full
evaluation time are additional to that update duration.
Both expert charts show completed evaluations during fitting, using the same
recording-balanced heldout loss as final checkpoint selection. “Best so far”
remains provisional until the expert finishes. The update counter reaching its
ceiling (for example 800/800) still leaves final validation and the checkpoint
save; AR progress identifies that phase and shows its elapsed time. A full
evaluation can take several minutes on this laptop.
NAR startup also validates every frozen conditioning cache on the CPU before
loading the GPU model. Its initial evaluation runs the configured validation
windows at three fixed noise levels before update 1. Native progress reports cache files
validated and evaluation windows completed separately from optimizer updates;
0/400 during these phases does not mean the worker is idle. Validation and
initial evaluation run again when the first fit starts after preflight. A NAR
resume revalidates the caches and restores optimizer state, but skips the initial
baseline evaluation. Existing runs retain their frozen native executable; older
executables expose activity/elapsed time, while new runs provide exact counters.
New requests are pinned to recipe version 4. It keeps everything in recipe 3
and adds a streamed AR teacher cache. Before the first fit, the native trainer
writes one F32 GGUF per training window (`.partial`, then renamed), and the
coordinator records each file's SHA-256 in `teacher/index.json`. The fitter checks
every header and exact prefix/codes at startup, decodes one window per update,
and never recomputes teachers on resume. The coordinator re-hashes the cache
before and after every fit. See [the teacher cache measurements](training-history.md#recipe-4-streamed-ar-teacher-cache-2026-10-28).
Recipe 3 retains recipe 2's heldout
validation and maximum-context NAR preflight. Preflight verifies cache
checksums and inspects all headers, then tests one training sample padded to the
maximum context across training, holdout and retention caches. The fitter still
validates and fingerprints the complete dataset before its first update. Recipe
3 fingerprints encoded files without expanding every cache to F32 first, while
retaining all coordinator SHA-256 checks and native provenance/shape checks.
Recipes 1 and 2 retain their original policies and frozen executables. Fingerprint
versions are bound to checkpoints; switching versions requires a new run.
See [handoff measurements and parity checks](training-history.md#recipes-2-and-3-preflight-and-fingerprints-2026-10-27).
The [final optimization measurements](training-history.md#recipes-2-and-3-preflight-and-fingerprints-2026-10-27)
cover the byte audit and real-window CUDA parity.

## Dataset and recipe

Provide at least two distinct WAV/FLAC recordings, with matching UTF-8 TXT
sidecars. Captions currently require explicit BPM and major/minor key, e.g.
`glitch hop, neurofunk, intricate breakbeat, 88 bpm, D minor`.
The style words and trigger become the caption; tempo/key enter the normalized
score. Source audio and captions stay read-only. Duplicate audio is rejected.
Scores retain absolute transcribed notes and triplets on a 12-tick quarter grid.

Preparation uses full-track v9 semantic encoding and real, bar-aligned windows
throughout every recording. Roughly 15% of recordings at least as long as the
window (at least one) become deterministic holdouts. Neighboring windows never
straddle training/validation. Missing metadata requires dataset correction;
captions are never invented.

A recording shorter than the window has no window to train. In a run that
trains AR on song starts (`lyrics` or `ar_seconds`), it still trains AR on its
whole length, padded like any song shorter than `ar_seconds`, and always in the
training split; NAR never sees it. Any other run skips it, and the run's state
lists it under `skipped` with the reason. Either way it is never padded into a
window. A run needs at least two recordings as long as the window.

Review recording splits, captions, window coverage, exclusions and estimated
conditioning disk use, then start **Train AR + NAR**. The advanced defaults are:

| Setting | Default |
| --- | --- |
| Window | 30 seconds |
| AR | DoRA, rank 32, LR 2e-5, teacher KL 0.2, ceiling 800 updates |
| NAR | LoRA, rank 32, LR 3e-5, uniform noise schedule, 400 updates |
| Save / heldout validation | Every 100 updates and the final update |
| Validation scope | All heldout recordings and any retention examples; full training diagnostics optional |
| Selection | Minimum recording-balanced heldout AR CE / NAR flow MSE |
| Sampling | Shuffled recording-balanced windows |
| Conditioning | AR-only CUDA prefill, original precision, lossless F16 K/V, resident model reuse |
| VAE targets | Native GGML F32 encoder, 128-frame cores, 16-frame internal halos; native audio reader/polyphase resampler |

These defaults follow the full Koan experiment, whose selected pair was AR
DoRA500/NAR400. They do not force step 500 for a new dataset. **The initial UI
workflow does not generate the neutral replay/retention examples used in that
research run**; generalization and musical defaults still need broader listening
validation before release. The underlying research CLI continues to support
explicit auxiliary examples. Rank (2 to 128; rank 1 is not a useful adapter
and GGML's CUDA OUT_PROD rejects it), family, learning rates, budgets, seed, KL
and evaluation cadence are advanced controls. NAR uses LoRA; planning training and
score dropout are not product controls.

60-second windows are experimental: full AR training spilled into WDDM shared
memory on this laptop and was much slower. Faster cache preparation does not
change that training limit.

## Instrumental companion

The base model tends to sing when it was not asked to. The instrumental
companion exists to stop that, so by default every run trains on top of it:
the AR fit stacks it as a fixed adapter (`--fixed-lora`), NAR conditioning
prefills through it before the selected AR, and its SHA-256 is part of the AR,
teacher-cache, conditioning and NAR run identities.

`"companion": "none"` (in the web UI, **Instrumental companion · None**) is
chosen when a run is created and trains the style against the bare base. The AR
fit fixes no adapter, conditioning uses the selected AR alone, and each
identity records `companion_sha256: null`. The runtime's companion need not be
installed for such a run. `"companion": "instrumental"` is the default and is
the same as leaving the key out. Run settings record only `"none"`, so every
earlier run keeps its settings and hashes, and a run cannot switch after
creation.

Data preparation is the same for both choices. Every window is captioned
`"<trigger>. <style>."`, where the style is the sidecar's caption without its
tempo and key, and its score and prefix are built with `--instrumental`, so the
trained prefix is exactly what an `instrumental: true` request sends. That
keeps the two kinds of style directly comparable on one dataset. A dataset with
vocals is prepared with its lyrics instead; see [Lyrics](#lyrics).

How the style was trained decides how it renders (see
[server](server.md#trained-styles)): a companion style takes only instrumental
requests, with the companion stacked first; a style without one takes ordinary
requests, lyrics included. Whether the bare-base style stops singing by itself
depends on the dataset and is not guaranteed.

## Lyrics

`"lyrics": true` (it requires `"companion": "none"`) prepares a dataset that
has vocals. Put each recording's lyrics beside it as `<stem>.lyrics.txt`:
`song.wav`, `song.txt` (the caption) and `song.lyrics.txt`. Write them the way
a lyrics request sends them, with section tags on their own lines:

```text
[Verse 1]
first line
second line

[Chorus]
...
```

The trainer drops a UTF-8 BOM, turns `\r\n` into `\n` and trims the ends.
Nothing else changes: tags are not checked or rewritten, and lyrics without
tags are used as they are. A recording without a sidecar, or with an empty one,
is prepared as instrumental music exactly as before, so one dataset can mix
both. Without the setting, lyrics sidecars are ignored. The sidecar's SHA-256
is part of each vocal window's identity, so editing lyrics after preparation
needs a new run, like editing a caption.

Inference plans a whole song from its full lyrics and renders it from the
start, and ostris/ai-toolkit trains YuE2 the same way: the full lyrics, style
and score form the prefix and the AR loss runs from the song's first codec
token. A lyrics run trains AR the same way, from each vocal song's start, for
as much of the song as `ar_seconds` asks:

- **AR** trains each vocal recording on its opening segment, twice. The
  segment is its first window by default, or its first `ar_seconds` (the whole
  song when that is longer than the song). Both prefixes are the ones a lyrics
  request sends: the instruction, `[Tags]` with the caption
  `"<trigger>. <style>."`, and `[Lyrics]` with the full lyrics. One then
  carries the segment's score (`symbolic_mode` full, the server default for
  lyrics); the other has none (`symbolic_mode` off, ai-toolkit's
  `abc_dropout`). A score shorter than the song stops where the segment stops,
  where a planned score would continue. A recording's later windows would pair
  the full lyrics with audio from the middle of the song, so AR does not train
  on them.
- **NAR** trains on every window, each conditioned on the same full-lyrics
  prefix with that window's score, like ai-toolkit's random NAR window.
- **Instrumental recordings** in the same run keep every window for both
  experts, captioned and prefixed as instrumental music.

A vocal score keeps its vocal lane (`yue2-score` runs without
`--instrumental`). Preparation writes the windows to `data/dataset.json` as
usual and the AR examples to `data/ar-dataset.json`, which the AR fit, its
teacher cache and the review estimates read. The score-free example needs no
transcription, so it is prepared even when the opening segment's score is
refused (the normalizer refuses a real meter change, for example) or the scored
example exceeds the fitter's 24576 positions. The normalizer engraves the meter
that covers most of a segment. It ignores a stray meter that the transcriber
often reports for the first fraction of a second (1/8, 3/8 or 5/8 before the
real 4/4, 3/4 or 2/4) when such meters cover less than one bar of the main one
in total. A longer change is refused, since one `M:` line cannot engrave it. Then only the score-free example
trains, and its `score_error` says why. A recording left with neither is listed
under `excluded_recordings` in `ar-dataset.json` with the reason. In every case
the recording's usable windows still train NAR. A run whose training or
validation split is left with no AR example is refused.

A dozen songs give two dozen AR examples whatever their length. Lower
`ar_steps` for a dataset that small; the heldout selection still chooses the
step. The review reports `ar_train_examples` and `ar_validation_examples` beside
the NAR window counts.

### AR length and VRAM

`ar_seconds` (from `window_seconds` to 600; recorded only when given) sets how
much of each song's start AR trains on, in a lyrics run or an instrumental one.
An instrumental recording's segment carries the prefix an `instrumental: true`
request sends (its score with the vocal lane moved to the instruments) and
trains only with its score: the engine refuses an instrumental request without
one, so a score-free instrumental example would match no request. When an
instrumental segment's score is refused, that recording trains AR on its
windows instead. With the
default 30-second window, an example is the prefix (lyrics usually 300 to 700
tokens, plus the window's score) and 750 frames: about as much as an
instrumental window, which fits an 8 GB GPU. A longer segment is transcribed
and scored once, as one piece. A song shorter than `ar_seconds` trains whole,
padded to the run's longest example: its padding gets zero label and teacher
rows and the loss averages over its real frames only, so a padded example's
loss equals its unpadded loss (checked on CUDA to 6.7e-6 at 500 of 750 frames).
A run with `ar_seconds` counts AR updates directly (`training.steps` in
`ar-job.json`), since a token budget in window lengths no longer says how many.

**Longer needs more VRAM, now about linearly.** The AR fitter runs attention in
blocks of query rows (each block attends to the keys before it, and the
backward pass recomputes each block), the semantic logits and cross entropy in
blocks of 512 rows, and each layer's output/MLP graphs in blocks of about 2,048
rows, all in one shared workspace. Memory then grows with the positions, not
their square, and gradients match the former dense graphs to F32 rounding
(`yue2-ar-attention-test`; `--dense-attention` keeps the dense graphs).
Measured on a DGX Spark GB10 (CUDA, Q4_K_M base, DoRA rank 32, KL 0.2,
synthetic examples), peak GPU memory of one fitter process and seconds per step:

| Positions | About | Dense peak | Dense s/step | Blocked peak | Blocked s/step |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,899 | 30 s with lyrics and its score | 4.65 GiB | 2.33 | 3.39 GiB | 2.31 |
| 2,999 | 60 s | 6.71 GiB | 4.36 | 3.40 GiB | 4.29 |
| 4,249 | 90 s | 10.59 GiB | 7.36 | 3.74 GiB | 7.03 |
| 5,499 | 120 s | 14.71 GiB | 11.08 | 4.18 GiB | 9.79 |
| 7,999 | 180 s | 25.23 GiB | 20.0 | 4.90 GiB | 17.4 |
| 9,999 | 240 s, a whole 4-minute song | 36.04 GiB | 29.4 | 5.48 GiB | 25.7 |
| 14,999 | 400 s | — | — | 7.18 GiB | 53.4 |
| 19,999 | 560 s | — | — | 8.82 GiB | 94.3 |
| 24,575 | 600 s with a long prefix, the cap | — | — | 10.39 GiB | 143.9 |

Vulkan on an 8 GB RTX 5070 Laptop (process memory, desktop excluded): 4.4 GiB
at 1,899 (8.0 s/step), 5.1 GiB at 5,499 (34.5 s), 5.9 GiB at 7,999 (57.5 s) and
6.3 GiB at 9,999 (78 s). A real dense 180-second fit on the Spark (8,460
positions, padded examples) had peaked at 27.3 GiB at 29.2 s per step. So whole
3-to-4-minute songs fit a 16 GB GPU, and an
8 GB one. A score-free example has no score tokens, so it is far shorter than
the scored one for the same song. The review reports `ar_positions` (the
longest prefix plus the longest example) and `estimated_ar_vram_gib`,
interpolated from this table and continued along its last segment past it.
`capabilities` publishes the same points under `lyrics.ar_vram`.

Padded rows of a shorter example now get exactly zero gradient: GGML's
cross-entropy gradient assumes every label row sums to one, so the logits are
multiplied by each row's 0/1 weight first (a padded and an exact-length run of
the same example agree to 2e-6 on the CPU).

The published sidecar records `instrumental: false` when any recording was
prepared with lyrics, and its `prompts` list the vocal captions after the
instrumental ones (`prompts.json` keeps them apart as `dice.vocal` and
`dice.instrumental`). `capabilities` lists `lyrics` among `request_settings`
and describes it under `lyrics`:
`{"sidecar": ".lyrics.txt", "requires_companion": "none", "ar_examples": "song-start", ...}`,
with `ar_seconds` (`default`, `minimum`, `maximum`, `vram_heavy: true`) and the
`ar_vram` table. In the web UI it is **Lyrics · Train with lyrics sidecars**,
which also chooses no companion, and **AR length from song start**.

## Run ownership, stopping and publication

Run IDs/names are unique. Requests and resolved configuration remain immutable;
helpers verify model, executable/backend, source and cache hashes. Stop requests
checkpoint after the current native update, or finish the current preprocessing
item. A stop request retains ownership until the worker exits. Resume uses the
native optimizer, noise RNG and recording/window sampler state in a new segment.
Completed-fit selection can be recovered without adding updates.

The server unloads its inference models before launching the worker and rejects
new compute requests while the worker lives. PID plus creation identity prevents
PID-reuse mistakes. The worker waits for committed ownership before touching
the device, recognizing the Windows venv redirector as well as a direct Python
process. A newly constructed server adopts an existing worker from the
registry. On Windows, a worker-owned Job Object terminates descendants if the
coordinator crashes. Normal monitoring errors still wait for the child. Worker
status and checkpoints survive closing the browser; keep the local runtime and
dataset paths available. Interrupted/incomplete preprocessing with missing
provenance fails visibly rather than adopting unverified bytes.

After both stages, review the separate metrics and audition checkpoints. Publish
explicitly when satisfied. Publication verifies that all combined expert tensors
match the selected source checkpoints, retains DoRA normalization metadata, and
writes `<run-id>-F32-LoRA.gguf` plus `.training.json`. The sidecar records source
hashes, base compatibility, the companion, trigger and real training captions.
Two of its fields describe how the style renders, and `/loras` returns the
sidecar unchanged under `training`:

| Field | Shape | Meaning |
| --- | --- | --- |
| `instrumental` | bool | The windows were prepared as instrumental music. `true` unless a [lyrics](#lyrics) run prepared at least one recording with its lyrics. |
| `companion` | object or `null` | `{name, path, sha256, strength: 1, order: "before-style"}`: the frozen adapter a renderer must stack before the style, which also restricts the style to instrumental requests. `null` for a style trained without one. The key is always written. |

A client deciding whether to lock its instrumental toggle should key on
`companion` being non-null, not on `instrumental`. The inference dropdown uses the display name and its caption
button draws from that pool; old named choices/preferences are preserved.

The API is local, like the inference server. Do not expose it to untrusted
clients: dataset folder paths refer to the server's filesystem.

## Disk use

Most of a run's disk is two caches derived from the frozen AR expert, not the
dataset. On the 166-window, 38-recording laptop corpus (30-second windows):

| Item | Size | Lifetime |
| --- | ---: | --- |
| NAR conditioning (AR K/V, F16, 112 KiB per token) | 26.1 GiB | Until publish |
| AR KL teachers (recipe 4, F32) | 12.6 GiB | Until AR selection |
| Checkpoints, rank 32 (adapter plus AdamW state) | about 0.56 GB each | Step zero, heldout-best and latest kept |

Fits keep only step zero, the heldout-best and the newest resumable checkpoint
per expert. A checkpoint is removed only after its evaluation is recorded and a
newer complete state exists, so selection and resume are unaffected. The AR
teacher cache is released once AR selection completes, before NAR conditioning
is written, so peak disk is the larger of the two caches rather than their sum.
Dataset review reports `estimated_peak_disk_gib` and `free_disk_gib`; training
refuses to start when the remaining caches and checkpoints would not fit.

Publishing then releases the conditioning caches, optimizer states, other
checkpoints, probe diagnostics and audio slices, keeping the selected adapters,
manifests, metrics and logs. A released run cannot train again; start a new
run. Set `"keep_caches": true` when creating a run to keep everything for later
recalibration.

## Storage modes

Recipe 5 (the default for new runs) can trade training time or VRAM for the
two caches. Every mode is bit-identical to the cached default: optimizer
state, adapters, sampler state, losses and evaluations are equal, and each run
records its mode in its identity. Choose per run when creating it:

| Request key | Value | Disk | Cost |
| --- | --- | --- | --- |
| `teacher_storage` | `cache` (default) | AR teachers, 12.6 GiB on the full corpus, until AR selection | Fastest AR updates; teacher preparation once (47 s on 8 recordings) |
| | `online` | None | One extra common-model forward per AR update |
| `conditioning_storage` | `cache` (default) | All NAR conditioning, 26.1 GiB on the full corpus, until publish | Fastest NAR updates |
| | `rolling` | One segment's windows plus the heldout set | Regenerates each window before use, about 1.2 s each |
| | `resident` | None | The NAR fitter also holds the frozen AR expert and computes its K/V |

Rolling fits run in segments of 25 updates, ending on evaluation boundaries.
Before each segment the native sampler reports exactly which windows it will
draw; those are regenerated, checked against the size, FNV-1a hash, header and
SHA-256 recorded during preparation, and every other cache is deleted. With
full-scope evaluation every window is needed at every evaluation, so rolling
saves nothing; with heldout scope (the default) the saving grows with the
dataset. A small dataset whose windows nearly all fall in one segment saves
little.

The experts' weights don't overlap. The NAR fitter loads only the NAR expert,
2.7 GiB in BF16, and resident conditioning adds the AR expert without its LM
head, 3.3 GiB. On top of that come both workspaces and the window's K/V.
Dataset review reports `model_vram_gib` (weights only) per mode under
`storage_options`. With 30-second windows this exceeds an 8 GB RTX 5070
Laptop: memory spills into shared system memory and each NAR update takes
about 190 s instead of 1.5 s. Four-second windows still fit (0.47 s against
0.28 s cached).

Measured with 8 recordings (a different set on each machine), 30-second
windows, rank 32, 30 AR and 50 NAR updates; every mode identical to cached.
The Spark figures come from one `tools/verify_training_storage.py` run:

| Mode | DGX Spark (GB10, unified memory) | RTX 5070 Laptop (8 GB) |
| --- | --- | --- |
| AR `cache` | 2.85 s per update | 3.6 s |
| AR `online` | 3.86 s per update (+35%) | 2.9–4.9 s, in separate sessions |
| NAR `cache` | 1.21 s per update; 86 s fit; 6.8 GiB conditioning | 1.48 s; 99 s; 4.8 GiB |
| NAR `rolling` | 1.21 s per update; 215 s fit with regeneration | 1.62 s; 159 s |
| NAR `resident` | 1.91 s per update; 135 s fit; 3.5 s preparation | 188 s per update (spilled); stopped at update 36 |

Preparing conditioning generates every window once in both `cache` and
`rolling` modes, which took 50 s on the Spark. Resident skips that step, so its
total NAR time (139 s) roughly matches cached (136 s) with no conditioning disk,
on a GPU that holds both experts. The resident fit raised the Spark's used
memory by about 7.9 GiB. Memory-mapped weights count as page cache there, so
that figure understates the footprint.

Downstream trainers can query what an installation supports:

```bash
yue2-train-run capabilities --runtime training-runtime.json
```

This prints the recipes, the accepted request settings, each storage mode's
trade-off, and whether the native tools support it. To check that the modes
match the cached default on a machine, run:

```bash
python tools/verify_training_storage.py --runtime training-runtime.json --out outputs/storage-verify
```

Without `--dataset` it trains on two short synthetic piano recordings. Pass a
real dataset with `--window-seconds 30 --rank 32` for representative timings.

## Quantized base

Training runs against the Q4_K_M generation model as well as BF16, so an
installation that has only the inference base can train. Both carry the same
`yue2.checkpoint.sha256`, so a style trained on either loads on either.

The trainers keep the quantized weights quantized in VRAM and read each one as
F32 inside the training graph through `get_rows`, which dequantizes Q4_K and
Q6_K exactly on every backend. Training on Q4_K_M is therefore the same
arithmetic as training on an F32 copy of the dequantized weights; the base
itself is Q4_K_M's, not BF16's. `--dequantize-base` on `yue2-ar-train` and
`yue2-train` loads the weights as F16 instead: the reference the quantized path
was checked against. A checkpoint records which storage it trained on and
resumes only on the same.

On the laptop with 8 recordings, 30-second windows and rank 32:

| | AR update | AR peak VRAM | NAR update | NAR peak VRAM |
| --- | --- | --- | --- | --- |
| BF16 | 4.11 s | 7.76 GiB | 1.60 s | 4.17 GiB |
| Q4_K_M | 4.14 s | 5.07 GiB | 1.62 s | 2.34 GiB |
| Q4_K_M, resident conditioning | | | 2.50 s | 4.36 GiB |

Quantization frees 2.7 GiB in the AR fit and 1.8 GiB in the NAR fit at the
same speed, and makes resident conditioning practical on 8 GB: the NAR expert
is 0.84 GiB instead of 2.63, so the fitter no longer spills. Q4_K_M probe
gradients differ from BF16's (aggregate cosine 0.974) because quantization
changes the model; whether a style trained on it sounds different is a
listening question. `capabilities` lists the supported `base_encodings` and,
with a runtime, which `base` it trains on.

## Native workflow

`yue2-train-run` replaced the Python training orchestration one stage at a
time, so that a supervisor such as gary4local can train without Python. Each
stage was checked equal to the Python it replaced before the Python was
removed; [training history](training-history.md) records how. Training also
runs against the Q4_K_M base gary4local installs (see
[quantized base](#quantized-base)).

The server runs `yue2-train-run workflow --run RUN --action ACTION` for every
run. Each stage of a run is another `yue2-train-run` command, run as a child
with its own log, and can be run by hand:

| Stage | Command |
| --- | --- |
| Settings, inventory, review | `settings --request FILE`, `inventory --dataset DIR --window-seconds N --seed N [--lyrics]`, `review --run RUN`, `capabilities [--runtime FILE]` |
| Preparation | `prepare-semantic` and `prepare-scores --config RUN/ar-job.json`; `prepare-targets --dataset RUN/data/dataset.json --vae VAE --binary yue2-vae-encode --out RUN/vae-targets`; `prepare-conditioning --config RUN/ar-job.json --targets RUN/vae-targets/index.json --ar-adapter AR --binary yue2-train --out RUN/nar-conditioning [--storage rolling\|resident]` |
| Fitting | `fit-ar --config RUN/ar-job.json --family lora\|dora --phase probe\|fit\|post-probe\|select`; `fit-nar --config RUN/nar-job.json --phase ...`, each with `[--segment native-N] [--prune-checkpoints] [--resume STATE]` |
| Publication | `publish --run RUN`, `release-caches --run RUN` |
| Helpers | `score --events FILE --seconds S --bpm B --key K`, `identity --executable FILE`, `sha256 FILE...`, `materialize ...`, `setup ...` |

Runs the Python workflow started keep working. The native workflow writes
every file a run's identities hash exactly as the Python wrote it: JSON in
Python's key order, number formatting and escaping, with Windows line endings
on Windows. On a Windows checkout the Python recorded the CRLF digest of its
own scripts in preparation identities, where the native side records the
committed (LF) digest of the same scripts; resuming such a run keeps whichever
the run recorded. `source.wav` excerpts are the one file written differently:
the header differs from libsndfile's, and the samples, and so every
transcription, are the same.

A few rules follow Python's on purpose, so those runs resume unchanged:
rounding is half to even, captions match with Unicode word boundaries and
whitespace, and Windows sorts a dataset folder case-insensitively. Two are
narrower: caption digits and case folding are ASCII-only, and an audio file
gets the WAV and FLAC checks the native encoders apply. Research options the
Python carried (`inference_urls`, reused semantic or transcription manifests,
generated targets, auxiliary replay datasets) are refused.

Tests: `yue2-training-workflow-test` covers hashing, Python-style JSON,
captions, windows, scores, settings and audio headers;
`yue2-training-native-test` covers progress reading, evaluation history,
pruning, selection, the teacher cache, target matching, cache checks, rolling
regeneration, cache release, the disk check, run ownership and inventory.
Given the built `yue2-score`, `yue2-train` and `yue2-vae-encode`, it also checks
the score MIDI roundtrip and the trainer's progress events, and with
`YUE2_VAE_ENCODER_TEST_MODEL` (and `_DEVICE`) the VAE target resume.

## HTTP surface

- `GET /training`: embedded trainer.
- `GET /training/api/runs`: configured status, durable run history and progress.
- `POST /training/api/runs`: create a unique run and prepare its dataset.
- `POST /training/api/runs/<id>/train`: train the matched AR/NAR pair.
- `POST /training/api/runs/<id>/stop`: request cooperative checkpoint/stop.
- `POST /training/api/runs/<id>/resume`: continue verified preparation or fitting.
- `POST /training/api/runs/<id>/publish`: register the reviewed pair, then
  release training caches unless the run set `keep_caches`.

See [conditioning benchmarks](training-history.md#conditioning-cache-optimization-2026-10-27) for measured
speed/memory evidence and numerical limits. SA3 and gary4local remain unchanged;
the named-run/prompt-pool contract is intended to support their later integration.
