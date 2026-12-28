from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from filtering.encoder_assets import validate_encoder_assets


class EncoderAssetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "config.json").write_text("{}")
        (self.root / "tokenizer.json").write_text("{}")

    def test_config_and_tokenizer_without_weights_are_rejected(self):
        with self.assertRaisesRegex(FileNotFoundError, "weights are missing"):
            validate_encoder_assets(self.root)

    def test_lfs_pointer_is_rejected(self):
        (self.root / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abcd\n")
        with self.assertRaisesRegex(FileNotFoundError, "Git LFS pointers"):
            validate_encoder_assets(self.root)

    def test_missing_shard_is_rejected(self):
        (self.root / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"a": "model-00001.safetensors", "b": "model-00002.safetensors"},
        }))
        (self.root / "model-00001.safetensors").write_bytes(b"weight")
        with self.assertRaisesRegex(FileNotFoundError, "weight shards are missing"):
            validate_encoder_assets(self.root)

    def test_custom_encoder_does_not_accept_pickle_only_weights(self):
        (self.root / "pytorch_model.bin").write_bytes(b"weight")
        with self.assertRaises(FileNotFoundError):
            validate_encoder_assets(self.root, safetensors_only=True)
