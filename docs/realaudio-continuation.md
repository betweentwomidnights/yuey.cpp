# Instrumental and real-audio adapters

YuE2's optional Mothersuperior adapter pair adds two distinct capabilities:

- the instrumental AR adapter changes score-first planning and semantic
  generation so the instrumental toggle is materially more reliable; and
- the real-audio package maps source audio into YuE2 semantic codec IDs and
  supplies the matching NAR adapter needed to reconstruct those IDs.

The weights are not bundled in Git. Converted releases are available from
[`thepatch/YuE2-3B-GGUF`](https://huggingface.co/thepatch/YuE2-3B-GGUF), while
the conversion recipes below remain reproducible. Their upstream license is CC
BY-NC 4.0; downstream products must evaluate that license independently before
distributing or hosting them. yue2.cpp supplies generic conversion and runtime
support.

## Convert the adapters

The released safetensors omit PEFT's usual `.weight` suffix and the NAR package
contains four full replacement tensors in addition to rank-32 LoRA factors.
`convert_yue2_lora.py` handles both layouts directly:

```bash
python tools/convert_yue2_lora.py \
  --input YuE2-instrumental-cot-full-loras/ar_lora_inst_v3abc.bf16.safetensors \
  --type f16 \
  --output models/yue2-instrumental-cot-full-v1.0-F16-LoRA.gguf

python tools/convert_yue2_lora.py \
  --input yue2-mothersuperior-realaudio-tokenizer-v4/nar_lora_joint_v9.bf16.safetensors \
  --type f16 \
  --output models/yue2-realaudio-nar-v9-v1.0-F16-LoRA.gguf
```

The converter defaults to `alpha = rank`, matching the released adapters' scale
1.0 rule. `--base-sha256` can bind a converted adapter to one generation GGUF.
The two released adapters can be loaded together without a runtime phase switch:
the instrumental file targets the AR `self_attn`/`mlp` tensors, while the v9
file targets `nar_self_attn`/`nar_mlp` and the four NAR boundary replacements.
Do not assume that separation for unrelated third-party adapters; inspect their
target names before assigning them an automatic server role.

## Convert the semantic tokenizer

Download the unmodified `m-a-p/MERT-v2-FullSong` snapshot and the v9 tokenizer
head. Do not reuse the SheetSage2 GGUF: its attention adapter is merged into
MERT, while this tokenizer was trained against the unmodified parent.

```bash
python tools/convert_semantic_tokenizer_gguf.py \
  --mert models/MERT-v2-FullSong \
  --head yue2-mothersuperior-realaudio-tokenizer-v4/tokenizer_head_joint_v9.bf16.safetensors \
  --out models
```

The resulting GGUF contains MERT layer-20 plus the eight-layer, 25 Hz,
32,768-class tokenizer head. It is loaded only during `/continue` and released
before the 3B generation model is loaded.

## The WannabeTokenizer

[WannabeTokenizer V3](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer)
by ManyOtherFunctions is an optional second tokenizer. It was made for the stock
NAR, so it needs no adapter. Its checkpoint includes its own encoder. Download
`WannabeTokenizerV3.safetensors` from that page, then convert it:

```bash
yue2-tokenizer-convert --checkpoint WannabeTokenizerV3.safetensors --output-dir models
```

That takes about ten seconds and needs no Python, so an app can do it for its
user. `tools/convert_wannabe_tokenizer_gguf.py` does the same and can also keep
the weights in F32.

Choose it with `"semantic_tokenizer": "wannabe-v3"` in a `/continue` request, or
for the whole server with `--semantic-tokenizer wannabe-v3`.

**License.** Its page states no license of its own, only that the upstream
model licenses apply (YuE2 is CC BY-NC 4.0). yue2.cpp does not publish the GGUF.
Ask its author before distributing or hosting it.

What it does differently:

- It recovers more of YuE2's own codes: 21.9% exact on four generated songs,
  against 17.0%. Many codes sound alike, so neither figure reads as an error
  rate.
- On four instrumental clips the rebuilt opening followed the source more
  closely (two seeds each: harmony match 0.94 against 0.86, rhythm match 0.91
  against 0.73, tone error 1.5 dB against 2.8). The tone and harmony of the new
  music after it did not measure better or worse. Its level stayed closer to the
  source's, mostly because of one clip where the other tokenizer's continuation
  collapsed by 15 to 24 dB.
- It reads loudness into the codes, and YuE2 renders what they say. Audio
  outside -19 to -13 dBFS is moved to the nearest edge before it is read, and
  the server takes that gain back off the render. `meta.tokenizer_gain_db`
  reports it.

The converter refuses the ACE Music Flash fine-tune of this tokenizer. It speaks
Flash's codes, one frame off from YuE2's.

## Start the service

```bash
yue2-server --models-dir models --encoding Q4_K_M \
  --instrumental-lora yue2-instrumental-cot-full \
  --continuation-lora yue2-realaudio-nar-v9
```

With this tokenizer, `/continue` requires the continuation adapter. This is
deliberate: semantic tokens produced by the real-audio head should not be
rendered through unrelated stock NAR weights. The server transcribes the input for an ABC planning prefix,
extracts its audio-semantic prefix, extends both, and returns one reconstructed
source-plus-continuation WAV.

With `splice_source: true` the opening of that WAV is the caller's recording
instead of a reconstruction. The flow is held to the source's VAE latents while
it renders the new music, and the source is then spliced back over the opening.
[The source splice](server.md#the-source-splice) has the request fields.

A native host can do the same: put `VaeEncoder` latents in
`FlowOptions::known_latents`, up to `continuation_handoff_seconds`, and pass
the finished audio to `splice_continuation_source`
(`yue2/continuation_splice.h`). The C ABI does not expose either yet; its
`semantic_prefix` still returns the model's own rendering of the opening.
