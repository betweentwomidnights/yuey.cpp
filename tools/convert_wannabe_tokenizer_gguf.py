#!/usr/bin/env python3
"""Convert WannabeTokenizer V3 to GGUF.

WannabeTokenizer is an unofficial audio tokenizer for YuE2 by
ManyOtherFunctions. One checkpoint holds its fine-tuned 14-layer causal MERT2
encoder and a cosine codebook head; no other download is needed.

Only checkpoints trained on YuE2's own codes are accepted. Those name a frame
offset of 1. The ACE Music Flash fine-tune names 0 and speaks Flash's codes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
    from safetensors import safe_open
except ImportError as exc:
    raise SystemExit(
        "converter dependencies are missing; install numpy safetensors gguf"
    ) from exc

try:
    import gguf_meta
    from convert_sheetsage2_gguf import output_array, sha256, tensor_name
except ImportError:
    from tools import gguf_meta
    from tools.convert_sheetsage2_gguf import output_array, sha256, tensor_name


BASENAME = "yue2-wannabe-tokenizer-v3"
SOURCE = (
    "Yue2-WannabeTokenizer",
    "ManyOtherFunctions",
    "https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer",
)
V3_SHA256 = "a0b758a0e14398f6aa73f54e66656bc02fc49cdf3aebfccd07ea0217f9b878ca"
LAYERS = 14
WIDTH = 1024
ADAPTER = 8192
CODE_DIM = 256
VOCAB = 32768
HEAD_SHAPES = {
    "head.adapter.norm.weight": (WIDTH,),
    "head.adapter.norm.bias": (WIDTH,),
    "head.adapter.gate.weight": (ADAPTER, WIDTH),
    "head.adapter.up.weight": (ADAPTER, WIDTH),
    "head.adapter.down.weight": (WIDTH, ADAPTER),
    "head.proj.weight": (CODE_DIM, WIDTH),
    "head.proj.bias": (CODE_DIM,),
    "head.codebook": (VOCAB, CODE_DIM),
}


def validate_metadata(metadata: dict) -> tuple[float, float]:
    """Check the tokenizer profile and return its loudness band in dBFS."""
    if metadata.get("format") != "yue2sem-tokenizer-1" or metadata.get("head.kind") != "cvq":
        raise ValueError("expected a yue2sem-tokenizer-1 checkpoint with a cvq head")
    if metadata.get("head.offset") != "1":
        raise ValueError(
            "expected a frame offset of 1; this checkpoint was not trained on YuE2's codes"
        )
    if metadata.get("head.instnorm") != "0":
        raise ValueError("instance-normalised heads are not supported")
    source = json.loads(metadata.get("head.source_spec", "{}"))
    if source.get("layer") != LAYERS - 1 or source.get("causal") is not True or source.get("chunk"):
        raise ValueError(f"expected an unchunked causal encoder read at layer {LAYERS - 1}")
    config = json.loads(metadata.get("encoder.config", "{}"))
    if config.get("sampling_rate") != 24000 or config.get("hidden_size") != WIDTH:
        raise ValueError("unsupported encoder configuration")
    low, high = json.loads(metadata.get("head.level_band", "[-21.0, -13.0]"))
    if not low < high <= 0:
        raise ValueError(f"invalid loudness band: {low}, {high}")
    return float(low), float(high)


def validate_tensors(source) -> None:
    names = set(source.keys())
    head = {name for name in names if name.startswith("head.")}
    if head != set(HEAD_SHAPES):
        raise ValueError(f"unsupported head tensor set: {sorted(head ^ set(HEAD_SHAPES))[:4]}")
    for name, shape in HEAD_SHAPES.items():
        actual = tuple(source.get_slice(name).get_shape())
        if actual != shape:
            raise ValueError(f"head shape mismatch for {name}: {actual} != {shape}")
    if any(not name.startswith(("head.", "encoder.")) for name in names):
        raise ValueError("checkpoint has tensors outside encoder.* and head.*")
    if f"encoder.layers.{LAYERS - 1}.final_layer_norm.weight" not in names:
        raise ValueError("checkpoint has too few encoder layers")


def output_name(name: str) -> str:
    if name.startswith("encoder."):
        return tensor_name("mert2", name[len("encoder."):])
    return "semantic_head." + name[len("head."):]


def unit_length(codebook: np.ndarray) -> np.ndarray:
    """Codes are chosen by cosine, so store the codebook ready for a dot product."""
    codebook = codebook.astype(np.float32)
    return codebook / np.maximum(np.linalg.norm(codebook, axis=1, keepdims=True), 1e-12)


def convert(args: argparse.Namespace) -> Path:
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise ValueError(f"missing checkpoint: {checkpoint}")
    print(f"[verify] SHA-256 {checkpoint}", file=sys.stderr)
    digest = sha256(checkpoint)
    if not args.no_verify and digest != V3_SHA256:
        raise ValueError(f"SHA-256 mismatch: expected {V3_SHA256}, got {digest}")

    storage = "f32" if args.keep_f32 else "f16"
    with safe_open(str(checkpoint), framework="numpy") as source:
        low, high = validate_metadata(source.metadata() or {})
        validate_tensors(source)
        parameters = sum(
            math.prod(source.get_slice(name).get_shape()) for name in source.keys())
        output = args.out.resolve()
        if output.suffix != ".gguf":
            output.mkdir(parents=True, exist_ok=True)
            output = output / gguf_meta.gguf_filename(BASENAME, storage, parameters)

        writer = gguf.GGUFWriter(str(output), "yue2-semantic-tokenizer", use_temp_file=True)
        # Its page states no license of its own; see docs/realaudio-continuation.md.
        gguf_meta.add_general(
            writer, BASENAME, "WannabeTokenizer V3 for YuE2",
            n_params=parameters, license_id="other",
        )
        gguf_meta.add_sources(writer, [(*SOURCE, None)])
        gguf_meta.add_file_type(writer, storage)
        # Not "semantic-tokenizer": runtimes that predate this one would pick
        # the file up as theirs.
        writer.add_string("yue2.component", "causal-semantic-tokenizer")
        writer.add_string("yue2.semantic_tokenizer.architecture", "mert2-causal-cvq-v1")
        writer.add_string("yue2.semantic_tokenizer.checkpoint_sha256", digest)
        writer.add_uint32("yue2.semantic_tokenizer.sample_rate", 24000)
        writer.add_uint32("yue2.semantic_tokenizer.frame_rate", 25)
        writer.add_uint32("yue2.semantic_tokenizer.mert_layer", LAYERS - 1)
        writer.add_uint32("yue2.semantic_tokenizer.frame_offset", 1)
        writer.add_uint32("yue2.semantic_tokenizer.vocab_size", VOCAB)
        writer.add_float32("yue2.semantic_tokenizer.level_low_db", low)
        writer.add_float32("yue2.semantic_tokenizer.level_high_db", high)
        for name in sorted(source.keys()):
            array = source.get_tensor(name)
            if name == "head.codebook":
                array = unit_length(array)
            writer.add_tensor(output_name(name), output_array(array, args.keep_f32))

    print(f"[write] {output}", file=sys.stderr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="WannabeTokenizerV3.safetensors")
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory or explicit .gguf path")
    parser.add_argument("--keep-f32", action="store_true")
    parser.add_argument("--no-verify", action="store_true",
                        help="accept another checkpoint of the same profile")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        convert(parse_args())
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"convert_wannabe_tokenizer_gguf: {exc}") from exc
