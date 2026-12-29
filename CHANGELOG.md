# changelog

## v0.3.14

**rephrase a 3/4 score in 4/4.** it keeps the tempo and holds the last beat of
each bar for two. when a meter edit can't take a score, the error now names the
bar in the way.

## v0.3.13

**transcriptions keep their beat.** with chords on, SheetSage2 sometimes loses
or repeats a beat, which left a stray 3/4 or 1/4 bar in a 4/4 song and put
every later note a beat off the recording. it happened in 11 of the 19
recordings we tried. the score and its midi now get that beat back. half bars
and marked meter changes stay as they were. acemusic.cpp transcribes with the
same tool, so its remixes get this too.

**rephrase a 6/8 score in 4/4.** it's the reverse of the 6/8 edit. both now
ignore an opening pickup when they work out the tempo.

## v0.3.12

**rephrase a score in 6/8.** the score editor can regroup a 4/4 score around
two dotted-quarter beats per bar. the edit keeps the pitches, chord symbols
and ties, and adjusts the tempo to keep the song close to its original length.

## v0.3.11

**the server can keep recordings by default.** `--splice-source`, or
`YUE2_SPLICE_SOURCE=1`, turns `splice_source` on for `/continue` requests that
don't mention it, so gary4local can offer it as a setting for every client. a
request can still turn it off with `splice_source: false`. `/props` reports the
default as `continuation_splice_source`. it's off unless you set it.

## v0.3.10

**an audio continuation can keep your recording.** `/continue` returns the
model's rendering of the whole song, opening included. with
`splice_source: true` it puts the source audio back over the opening, as sa3.cpp
and acemusic.cpp do, and hands over to the new music 200 ms before the source
ends. it's off by default while it's being evaluated, so existing requests
return what they did before.

pasting alone wasn't enough here. YuE2 rebuilds the opening from semantic
codes, so it plays the same notes in its own sound: over five clips that
opening didn't correlate with the source at all, and sat between 0.43 and 1.44
times its level. so the source is also encoded with the YuE2 VAE, and the flow
is held to those latents while it renders what comes next. at the handoff the
render now matches the source (correlation 0.74 to 0.97) at the same level to
within 2.5%, and the new music's tonal balance sits a little closer to the
recording's, in 11 of 13 pairs with the same seed. it adds about half a second
to a job. the model still chooses the arrangement, so the next section can
come in quieter or louder than the source.

the bundled UI has a **keep my recording** checkbox for it. `mask_overlap`,
`splice_xfade` and `splice_gain_match` work as in sa3.cpp, `anchor_source` turns
off the latents alone, and `meta.splice` reports what was done. see
[docs/server.md](docs/server.md#the-source-splice).

**a second tokenizer for audio continuations, if you want it.**
[WannabeTokenizer V3](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer)
by ManyOtherFunctions now runs natively. on four instrumental clips yuey's
version of the opening followed the recording more closely with it. the new music
measured about the same, except on one clip whose continuation used to drop by
15 to 24 dB and no longer does. it needs no continuation adapter. download the
checkpoint from its author, convert it with the new `yue2-tokenizer-convert`,
then send `semantic_tokenizer: "wannabe-v3"` or start the server with
`--semantic-tokenizer wannabe-v3`. nothing changes without it. it isn't in the
model downloads, because its page states no license of its own. see
[docs/realaudio-continuation.md](docs/realaudio-continuation.md#the-wannabetokenizer).

**`keep_models: true` no longer runs an 8 GB card out of memory.** on Vulkan, a
few `/continue` jobs in a row could end in `ErrorDeviceLost` while
transcribing, and the server then hung. the resident generator was holding on
to its 1.8 GB decode buffer, so the transcriber loaded beside it filled the
card, Windows paged GPU memory to system RAM, and the stalled work hit the GPU
timeout. the VAE now frees that buffer after each decode, and before loading a
model beside a resident one the server checks free memory and releases the
resident one if they don't fit. the generator's weights are released before
the decode on the same terms. the default, which unloads between jobs, ran
the same jobs without failing.

**ggml moves to `b0281cbe`,** upstream v1.2.0 with our shared patches. the bump
checks compared transcription, generation and training outputs on CUDA, Vulkan
and Metal before and after, and they matched byte for byte. it also adds two
things yuey.cpp doesn't turn on: `GGML_CUDA_GRAPHS_PRE_VOLTA=1`, which allows
CUDA graphs on Pascal cards, and splitting a graph so only part of it replays.

## v0.3.9

**ggml moves to `4789417a`,** which adds the `GGML_METAL_N_CB` environment
variable: how many command buffers a Metal backend splits each graph into.
iOS fails a command buffer that holds the GPU too long, and stems.cpp needed
it on an iPhone. yuey.cpp doesn't set it and the default stays 1, so nothing
changes at runtime.

## v0.3.8

**training runs on macOS with Metal.** validated on an Apple M4: a real run
prepared, fit AR and NAR, published its style, stopped, continued from its
checkpoint, and rendered with the style. the training tools now ship in the
macOS package, and local training ownership works there: the server and the
worker identify a process by its kernel start time from `sysctl` where Linux
reads `/proc`. a device name also matches the ggml backend's own name, so
`"metal"` finds Metal's `MTL0` as `"cuda"` finds `CUDA0`, and
`yue2-train-run setup` writes `"metal"` on macOS. ggml moves to `ccf617d2`,
which adds the Metal `DIAG_MASK_INF` kernel the AR trainer's row-blocked
attention needs; before it, an AR fit couldn't start on Metal. an M4 Air
takes about 29 s per AR update on 30-second windows, about 13 times the DGX
Spark, with a peak of 2.9 GB.

**stop and continue work on Linux and macOS.** the server forked the training
worker while it held the registry lock, without close-on-exec, so the worker
and every stage under it held the lock for the whole run: every stop, resume
and admission answered "Training registry is busy". they also inherited the
server's listening socket. both forked children now close every descriptor
above stderr before starting, and the lock is close-on-exec. Windows was not
affected.

**a recording shorter than the window trains with `ar_seconds` or `lyrics`.**
v0.3.7 kept such a recording for AR, but the last check in preparation counted
only window scores, and a recording that short has no window, only its
opening. so the run failed after transcribing everything, with "At least one
whole recording has no eligible score in train". the opening now counts toward
its split: a vocal recording's always, an instrumental one's when its score is
eligible. recordings with windows are checked as before.

**`yue2-train-run setup` finds the transcriber on a fresh install.** it looked
for `sheetsage2-mert2-f16.gguf`, the old Python setup's name, while `models.sh`
and `models.cmd` install `sheetsage2-mert2-0.7B-v1.0-F16.gguf`. it now takes
either, preferring the release name.

## v0.3.7

**a recording shorter than the training window no longer stops the run.**
every recording had to be at least as long as the window, so one short
track in a dataset failed preparation. a run that trains AR on song starts
(`lyrics` or `ar_seconds`) now keeps it: it trains AR on its whole length,
padded like any song shorter than `ar_seconds`, and always in the training
split, since it has no window to evaluate. any other run skips it and lists it
in the run's state under `skipped`, with the reason. holdouts come only from
recordings as long as the window, and a run still needs two of them.

**requests can set the score sampler.** yuey plans a score with its own
sampler (temperature 0.7, top-k 30, top-p 0.9), but only the semantic one was
settable over HTTP. `/plan` and `/generate` now take `abc_temperature`,
`abc_top_k` and `abc_top_p`, checked before any model loads, and `/props`
lists `score_sampling`. they do nothing when the request supplies a score.
the YuE2 sv-billie LoRA, for one, recommends 0.8 / 40 / 0.925 when planning.

## v0.3.6

**a stray opening meter no longer refuses a training score.** the
transcriber often reports a meter such as 1/8 for the first fraction of a
second before the real 4/4, 3/4 or 2/4, and the score normalizer refused any
segment with two meters ("Changing meter needs explicit review"). it also took
the first meter it saw. it now engraves the meter that covers most of the
segment and ignores others that cover less than one bar of it in total; a
longer change is still refused. on the billie dataset this recovers 15 of the 17
refused 30-second windows. scores that had one meter are unchanged.

**a style can train on recordings with vocals.** a run created with
`"lyrics": true` (it needs `"companion": "none"`; in the trainer,
**Lyrics · Train with lyrics sidecars**) reads each recording's lyrics from
`<stem>.lyrics.txt` beside it, written as a lyrics request sends them, with
`[Verse]`/`[Chorus]` tags on their own lines. a vocal recording's windows are
captioned `"<trigger>. <style>."`, keep the score's vocal lane, and carry the
prefix a lyrics request sends: the style, the full lyrics, then the window's
score. inference plans and renders a whole song from its full lyrics, so AR
trains each vocal song from its start, once with the segment's score and once
without one (`symbolic_mode` off, like ai-toolkit's ABC dropout). NAR still
trains on every window. by default the segment is the first window, which fits
an 8 GB GPU. `"ar_seconds"` (up to 600) lengthens it, up to the whole song,
in lyrics runs and instrumental runs alike (an instrumental segment trains only
with its score, as an instrumental request needs one, and falls back to its
windows when that score is refused);
songs shorter than that train whole, padded, with the padding left out of the
loss. the AR fitter runs attention, logits and its MLP graphs in row blocks, so
memory grows about linearly: measured peaks run from 3.4 GiB for a 30-second
example to 5.5 GiB for a whole 4-minute song (36 GiB with dense attention), and padded rows get exactly zero gradient. a run's review reports `ar_positions` and
`estimated_ar_vram_gib`, and `capabilities` publishes the measured table. the
AR fitter now holds up to 24576 positions and 15000 frames. recordings without lyrics stay instrumental, so
one dataset can mix both. when an opening window's score is refused, the song
still trains AR on the score-free example, whose `score_error` says why; its
usable windows still train NAR. the published sidecar says `instrumental: false`, and its prompts add
the vocal captions. `capabilities` lists `lyrics` in `request_settings` and
describes it under `lyrics`, so a supervisor such as gary4local can detect it.
nothing changes for a run without the setting: only `true` is recorded, and
lyrics sidecars are otherwise ignored. see
[lyrics](docs/training.md#lyrics).

**trained captions drop "Instrumental music."** every instrumental training
window was captioned `"<trigger>. Instrumental music. <style>."`. the phrase
made no audible difference, and the `--instrumental` score and prefix already
mark the window as instrumental, so it is now captioned `"<trigger>. <style>."`,
like a vocal window. a published style's dice prompts lose the phrase too,
since they are its training captions. windows a run prepared before this
change keep their captions, so a run resumed across it can hold both forms.

## v0.3.5

**`yue2-lora-convert` imports a LoRA trained somewhere else.** the only
converter for a YuE2 LoRA from Hugging Face was `tools/convert_yue2_lora.py`,
which needs Python and torch and isn't in the packages, so a supervisor such as
gary4local had no way to import one. the new native tool ships in the Windows,
Linux and macOS packages. it reads PEFT-style safetensors (F32, F16 or BF16),
one file covering both experts or a pair given as `--ar` and `--nar`, and
writes one `ID-F32-LoRA.gguf` with a `.training.json` sidecar in a new format,
`yue2-imported-style-v1`, so `/loras` lists it beside trained styles. a pair
with different ranks becomes one file: each factor is zero-padded to the
largest rank, which leaves its product unchanged, and each source's
`alpha / rank` and `--ar-strength`/`--nar-strength` are folded in. the
request's strength then scales the whole style. configs may use PEFT's
`r`/`lora_alpha` or plain `rank`/`alpha`. an import's `companion` is always
`null`, so it renders like any adapter, lyrics allowed. see
[imported styles](docs/server.md#imported-styles).

**a style can train without the instrumental companion.** every trained style
used to learn on top of the frozen instrumental adapter
(`yue2-instrumental-cot-full`), so it only rendered instrumental requests,
always with that adapter stacked first. a run can now be created with
`"companion": "none"` (in the trainer, **Instrumental companion · None**). the
AR fit then fixes no adapter, NAR conditioning prefills through the selected AR
alone, and the run's identities record `companion_sha256: null`. the default
is unchanged, and only `"none"` is written to a run's settings, so earlier runs
keep their settings and hashes. data preparation is the same for both:
instrumental captions, scores and prefixes, so the two compare directly on one
dataset.

a published style's sidecar now writes `"companion": null` for such a style;
`"instrumental"` still says how its windows were prepared, and is `true` for
both kinds. clients that lock an instrumental control should key on
`companion` being non-null, not on `instrumental`.

**`yue2-server` gates trained styles on their companion.** a style with one
behaves exactly as before. a style without one takes ordinary requests,
lyrics included (`[Instrumental]` too). its instrumental requests render the
way it was trained: full symbolic planning and no automatic instrumental
adapter. a DoRA style's norms were taken against the bare base, so the engine
can't stack the companion beneath it; an explicit
`use_instrumental_adapter: true` with one is refused at submit with a clear
message. a LoRA-family style without a companion may still ask for the stack,
which is untested.

## v0.3.4

**Windows tools read and write non-ASCII paths.** the tools took a narrow
`argv` and opened files through the legacy system code page, so a path
outside it reached them as `?`, and an accented name came back to the
orchestrator or into server JSON as invalid UTF-8. a dataset file named
`Jóhannsson- A Deal with Chaos` stopped a gary4local user's SA3 LoRA run the
same way. every executable now embeds a manifest that sets the process code
page to UTF-8 (Windows 10 1903 and newer), so `yue2-train`, `yue2-ar-train`,
`yue2-vae-encode`, `yue2-score`, `yue2-server` and the rest agree with
`yue2-train-run`, which already used the wide APIs. the native training test
now runs in a folder with accented and Japanese characters.

## v0.3.3

**a long source no longer buys a long render.** a continuation kept every
source bar and held only what it added to the natural-length ceiling, so
continuing a two-minute output ran about ten minutes and sounded worse for it.
`/continue`, and `/plan` or `/generate` with a scored `abc_prefix`, are now
held to `natural_max_seconds` as a whole, source plus new bars. a source that
leaves less than ten seconds of room (half the ceiling under twenty) is refused
with a `400` at submit, before anything is transcribed or loaded, and the
message names its length and the limit. `/cover` is as long as its source, so a
source longer than the ceiling is refused the same way. `/health` and `/props`
report the limit as `continue_max_source_seconds`. with the default ceiling of
180 a continuation source may run to 170 s, and with gary4local's 96 to 86 s.
an explicit `continuation_bars` or `target_bars` still sets how much is added.
a ceiling of `0` lifts every bound, as before.

**a tight ceiling no longer cuts a continuation's source.** the natural fit
lifted its outro from the plan's tail even when the room past the prefix was
smaller than the outro, which displaced the last source bars. the outro now
comes only from the new bars.

## v0.3.1

**ggml moves from `b77ae790` to `e3db5210`,** the shared fork on upstream GGML
0.29 ([ggml#22](https://github.com/betweentwomidnights/ggml/pull/22)). it keeps
the training kernels and backward ops and adds Metal cross-entropy, so AR LoRA
training now runs on Metal. AR and NAR training match PyTorch at both pins, and
on CUDA the AR oracle lands closer (loss error 2.5e-4 to 3.6e-5). transcriptions
are byte-identical. sampled generation gives a different take from the same
seed.

**NAR training runs on any GPU.** cache minting and `--generate-latents`
refused every device but CUDA, and conditioning accepted only `cpu` or `cuda`.
they now refuse only CPU. NAR preparation, LoRA, DoRA and the gradient probe run
on Vulkan (RTX 5070) and Metal (M4), and the NAR PyTorch check passes on both.
the training pipeline still defaults its device to `cuda`
(`tools/training/driver.cpp`), so the web UI's training stays on CUDA for now.

## v0.3.0

**train your own style.** `/training` in the web UI takes a folder of
recordings with TXT captions (style, tempo and key), reviews the dataset, fits
the AR style adapter, freezes its heldout-best checkpoint, prepares matched
conditioning and calibrates the NAR adapter. publishing puts the pair in the
models folder as one style with a caption pool, and it shows up in `/loras`
for inference. runs are named and durable: they survive server restarts, stop
after the current update and resume where they stopped. see
[docs/training.md](docs/training.md).

**training is native.** `yue2-train-run` runs every stage, and `yue2-server`
launches it for each run, so training needs no Python and no PyTorch:
`yue2-train-run setup --bin BIN --models-dir MODELS --out training-runtime.json`
writes the config `--training-config` reads. it replaced the Python workflow
one stage at a time, each checked equal to the Python before the Python was
removed, so runs the Python started still resume. `yue2-train-run
capabilities` reports the recipes, request settings and storage modes an
installation supports.

**it trains on the Q4_K_M base.** an installation with only the inference
model can train; `setup` uses BF16 when it's installed and Q4_K_M otherwise.
on an 8 GB RTX 5070 Laptop at 30-second windows and rank 32, Q4_K_M trains at
BF16's speed with 2.7 GiB less VRAM for AR and 1.8 GiB less for NAR. its
gradients match a dequantized reference (cosine 0.9999997). both bases carry
the same checkpoint fingerprint, so a style trained on either loads on either.
the base itself differs, so a style trained on Q4_K_M can sound different from
one trained on BF16.

**storage modes trade disk for time or VRAM.** recipe 5, the default, adds
`teacher_storage` (`cache`, `online`) and `conditioning_storage` (`cache`,
`rolling`, `resident`) to a run request; every mode gives the same results as
the cached default. dataset review estimates each mode's disk and VRAM, and
finished fits prune their checkpoints and release their caches after
publishing (`keep_caches` keeps them).

**the semantic tokenizer reads FLAC.** `yue2-semantic-tokenize` read WAV only,
so a FLAC dataset failed at its first semantic cache. a WAV decodes exactly as
before.

**ggml moves from `4ad3b30b` to `b77ae790`,** the shared fork on upstream GGML
0.27. it keeps the training kernels, backward ops and quantized `OUT_PROD`
(restored on Vulkan, which the merge had dropped) and carries the Metal Q4_K
scale precision fix. training results were byte-identical across the move.

**packages.** the Windows core zip carries `yue2-train-run` and the native
trainers beside the server, so a supervisor gets training with the runtime it
already installs; the standalone zip no longer ships Python scripts. local
training ownership runs on Windows and Linux; the macOS package has no
training.

## v0.2.4

**the Visual C++ runtime comes with the package.** the core zip now carries
`msvcp140`, `vcruntime140`, `vcruntime140_1` and `vcomp140` beside the
executables, from the Visual Studio that built them. Windows loads those before
System32, so yuey runs on a machine with an old or missing Visual C++
Redistributable, and a supervisor never needs an administrator install of one.
the package script fails if the runtime is older than the compiler, and
`BUILD-INFO.json` records its version. nothing else changed since v0.2.3.

## v0.2.3

**generation progress follows the work.** `/poll_status` used to reach 80%
before flow started, though flow is most of a generation's time: an M4 Air
render of 32 seconds of audio took about 15 seconds of semantic generation and
75 seconds of flow. progress now gives ABC planning 0–2%, semantic tokens
2–20%, flow 20–97% and decode 97–99%. a cover still reserves the first 15% for
transcription and a real-audio continuation the first 25% for its prefix.
progress never goes backwards, an unknown total leaves a stage at its start,
and only a finished result reports 100%. it's a work estimate, not an ETA.

**ggml moves from `60f49e09` to `4ad3b30b`.** that brings a tiled Metal im2col
kernel for batch-1 convolutions, which the VAE decode now uses, and a CPU
`im2col_f32` that splits work over output pixels. both only move data. the
Vulkan change keeps F32 kernels in fp32 for direct 2D/3D convolutions, which
yuey doesn't call. ggml-bump-check found every output identical on CUDA,
Vulkan, CPU and Metal.

## v0.2.2

short supplied scores now render instead of failing with `invalid YuE2 AR
sampling configuration`. a two-bar MIDI clip at 150 BPM lasts 3.2 seconds;
its audio budget, including the decay tail, is 130 tokens. the sampler used
to keep a 200-token minimum, which was more than that budget allowed.

the minimum now fits within the score's budget while still covering every
score frame. longer scores, explicit token budgets and real-audio prefix
minimums keep their existing behavior. this applies to short MIDI renders
and other supplied scores on every backend.

validated on CUDA and Vulkan with the original melody retained exactly in
exported MIDI, and on the rebuilt remote Spark backend through gary4juce.
a real-weight regression test covers the two-bar, 150 BPM case.

## v0.2.1

**continuation is faster, mostly by doing less.** an 8-bar audio continuation
of a 25-second clip went from 46s to 31s on CUDA and from 37s to 32s on Vulkan
(RTX 5070 Laptop, Q4_K_M). none of it changes the model; the changes cut
work whose result was thrown away:

- **planning composed three times the bars it kept.** the planning margin
  (`planning_overrun`, 2×) multiplied the whole target, and a continuation's
  target includes its transcribed prefix, so a 10-bar clip continued by 8
  stopped at 36 bars. the margin now covers only the bars being added: 26.
- **CUDA planned at half Vulkan's speed on the same GPU.** each CUDA decode
  step attends over every allocated cache row (that's what lets it replay as a
  graph), and a planning session allocated its whole 9000-token budget up
  front, so every planning token attended over ~10k masked rows. the cache now
  starts small and grows in 1024-row steps, copying on the device. only CUDA
  grows; the other backends never attend past what's written, so they
  allocate up front as before.
- **lm_head computed all 184,704 logits per token** and copied them all back
  to the host, while the semantic sampler reads 32,769 of them (the codes plus
  the stop token, one contiguous run). decode now computes only the rows the
  phase can sample, about a tenth of each semantic decode step.
- **every LoRA layer scaled its output by 1.0** as a separate op. both shipped
  adapters have alpha equal to rank, so that was ~200 no-op kernels in every
  decode step and every flow evaluation, about 6% of each. it's skipped when
  the scale is one. on Vulkan that also lets the matmul and its add fuse, which
  rounds differently in the last bits (logits within 0.004 of before).
- **the flow copied the whole AR cache in every layer of every ODE
  evaluation** to append its own keys and values. the cache is now allocated
  with room for them, and the flow writes them in place. bit-identical.

**a CUDA bug the cache change surfaced.** at a KV length that's a multiple of
256, ggml-cuda decodes with its vector flash-attention kernel, and that kernel
replays wrong logits from a captured CUDA graph (top-1 disagreed with CPU on
30% of steps from the first replay). the cache is sized to stay off those
lengths. this is also what broke the 256-rounded window tried before v0.2.0,
which was put down to partial views at the time.

**every job logs a one-line timing summary** without any debug variable: time
per stage, tokens per second for planning and semantic, milliseconds per flow
step, and how much audio came out. it's meant for testers to paste from
gary4local's log.

**the docs said `/continue` ignores the natural-length ceiling.** it doesn't:
a natural continuation keeps its source bars and is held to the ceiling by
what it adds, so a 25s clip at gary4local's 180s comes back at about 205s.
the code was right; `docs/server.md` now says so.

## v0.2.0

**the first release with prebuilt Windows packages.** there are two shapes. the
split core and GPU-backend zips are for gary4local, which unpacks core plus the
one backend a machine needs and installs the CUDA runtime separately, once, for
every native service. the standalone zip is for everyone else: server, both GPU
backends and the CUDA runtime in one folder, plus `models.cmd` to fetch the
models. it runs on NVIDIA, AMD and Intel GPUs because ggml loads whichever
backend the machine can use. [packaging](docs/packaging.md) has the details.

**`yue2-server` speaks the gary4local job contract** on port 8007:
`/generate`, `/cover`, `/continue`, `/transcribe` and `/plan`, with polling and
cancel, the same shape as the other gary services. `--props` and `--version`
answer without starting the server, so an installer can check what a package
can do before it runs anything.

**decode is roughly twice as fast on CUDA.** standalone ggml builds without CUDA
graphs, and the growing KV window yuey used broke graph replay anyway. yuey now
attends over the whole cache and replays each decode step as a graph.

**transcription works on Vulkan.** before this, every transcription on Vulkan,
and so every cover, remix and continuation, came back as garbage. the first bar
or two were right, then the decoder settled on one note at the wrong tempo. the
cause was the cached decoder reading its keys and values through a strided view
of the cache, which ggml's Vulkan backend computes wrongly. copying the view
first gives Vulkan the same score as CUDA. that matters most on AMD and Intel,
where Vulkan is the only backend.

**instrumental requests move the melody to the instrument lane** instead of
resting it, the way official YuE's instrumental tools do. a Vocal note that
overlaps an Ins note wins, and chords stay on Vocal. `instrumental_method:
"rest"` brings back the old behavior, and `YUE2_INSTRUMENTAL_METHOD` and
`YUE2_USE_INSTRUMENTAL_ADAPTER` set defaults for a whole server.

**remixes from transcription stopped coming out at half time**, and stopped
opening with a bar of silence. the tempo was being converted with the first
meter's denominator, so a pickup in 4/8 halved `Q:`. separately, the tracker
often found its first downbeat late, and that lead-in became a bar of rests.
covers now start on the first downbeat.

**planning.** the planner can choose the key itself. a key it's given is written
the way the model's scores spell it: `K:Eb`, not `K:D#`, which no score uses and
the MIDI export read as C major. `natural_max_seconds` caps how long a song the
planner writes for itself.

**score transforms.** `POST /score/transform` does quick edits for a score
editor: half and double time, transposition, melody to instrument, swapping the
lanes, and dropping the chords. `/health` lists which ones a server has. scores
are read the way official YuE's tools read the dialect, so an accidental carries
to its letter in every octave, and a tie keeps its accidental across the bar.

**FLAC on the wire.** uploads can be FLAC, and results come back as FLAC when
you ask for it with `audio_format`. that roughly halves the one response that
finishes a job.

**`/prompts`** serves a pool of style prompts for a client's dice button.
