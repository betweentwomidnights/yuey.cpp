#!/usr/bin/env python3

from __future__ import annotations

import json
import unittest

import numpy as np

from tools.convert_wannabe_tokenizer_gguf import (
    HEAD_SHAPES,
    output_name,
    unit_length,
    validate_metadata,
    validate_tensors,
)


def metadata(**changes):
    result = {
        "format": "yue2sem-tokenizer-1",
        "head.kind": "cvq",
        "head.offset": "1",
        "head.instnorm": "0",
        "head.source_spec": json.dumps({"layer": 13, "causal": True, "chunk": 0}),
        "head.level_band": "[-19.0, -13.0]",
        "encoder.config": json.dumps({"sampling_rate": 24000, "hidden_size": 1024}),
    }
    result.update({key.replace("__", "."): value for key, value in changes.items()})
    return result


class _Slice:
    def __init__(self, shape):
        self._shape = shape

    def get_shape(self):
        return self._shape


class _Source:
    def __init__(self, shapes):
        self.shapes = shapes

    def keys(self):
        return self.shapes.keys()

    def get_slice(self, name):
        return _Slice(self.shapes[name])


def tensors():
    return dict(HEAD_SHAPES, **{"encoder.layers.13.final_layer_norm.weight": (1024,)})


class WannabeTokenizerConverterTest(unittest.TestCase):
    def test_released_profile(self):
        self.assertEqual(validate_metadata(metadata()), (-19.0, -13.0))
        validate_tensors(_Source(tensors()))

    def test_refuses_the_flash_fine_tune(self):
        with self.assertRaisesRegex(ValueError, "not trained on YuE2's codes"):
            validate_metadata(metadata(head__offset="0"))

    def test_refuses_other_encoders(self):
        for spec in ({"layer": 20, "causal": True}, {"layer": 13, "causal": False},
                     {"layer": 13, "causal": True, "chunk": 30}):
            with self.assertRaisesRegex(ValueError, "causal encoder"):
                validate_metadata(metadata(head__source_spec=json.dumps(spec)))

    def test_refuses_tensor_drift(self):
        with self.assertRaisesRegex(ValueError, "head tensor set"):
            validate_tensors(_Source(dict(tensors(), **{"head.extra": (1,)})))
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            validate_tensors(_Source(dict(tensors(), **{"head.codebook": (32768, 128)})))

    def test_names_match_the_runtime(self):
        self.assertEqual(output_name("head.codebook"), "semantic_head.codebook")
        self.assertEqual(
            output_name("encoder.subsampling_module.0.weight"), "mert2.sub.0.weight")

    def test_codebook_is_unit_length(self):
        result = unit_length(np.array([[3.0, 4.0], [0.0, 0.0]]))
        np.testing.assert_allclose(result, [[0.6, 0.8], [0.0, 0.0]], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
