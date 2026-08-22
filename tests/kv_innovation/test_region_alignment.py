import json
import unittest
from pathlib import Path

from src.kv_innovation.analysis.semantic_regions import FrozenByteLevelDecoder, annotate_frozen_prompt, canonical_hash


ROOT = Path(__file__).resolve().parents[2]
PROMPT = ROOT / (
    "outputs/strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/"
    "shards/shard_00_lamp1_rag/prompt_inputs/LaMP-1/rag/f2ee3281c78fae0b9b1e.json"
)
NFC_PROMPT = ROOT / (
    "outputs/strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/"
    "shards/shard_06_lamp5_rag/prompt_inputs/LaMP-5/rag/29659ac7538ac841e484.json"
)
TOKENIZER = Path("/home/xiaopli2/models/Qwen2.5-7B-Instruct/tokenizer.json")


class RegionAlignmentTests(unittest.TestCase):
  def test_frozen_ids_decode_exactly_without_encoding(self):
    payload = json.loads(PROMPT.read_text(encoding="utf-8"))
    before = list(payload["prompt_token_ids"])
    annotation = annotate_frozen_prompt(
        FrozenByteLevelDecoder(TOKENIZER),
        payload["prompt_token_ids"],
        payload["rendered_prompt"],
        payload["raw_prompt"],
        payload["task"],
        payload["prompt_method"],
    )
    self.assertEqual(payload["prompt_token_ids"], before)
    self.assertEqual(annotation["prompt_token_ids_sha256"], canonical_hash(before))
    self.assertEqual(annotation["region_annotation_coverage"], 1.0)
    self.assertEqual(len(annotation["tokens"]), len(before))
    self.assertTrue(all(abs(sum(row["region_overlap_fractions"].values()) - 1.0) < 1e-9 for row in annotation["tokens"]))

  def test_explicit_tokenizer_nfc_normalization_is_recorded(self):
    payload = json.loads(NFC_PROMPT.read_text(encoding="utf-8"))
    annotation = annotate_frozen_prompt(
        FrozenByteLevelDecoder(TOKENIZER),
        payload["prompt_token_ids"],
        payload["rendered_prompt"],
        payload["raw_prompt"],
        payload["task"],
        payload["prompt_method"],
    )
    self.assertFalse(annotation["decoded_prompt_exact_match"])
    self.assertTrue(annotation["tokenizer_normalization_difference"])
    self.assertEqual(annotation["prompt_reconstruction_status"], "PASS_EXPLICIT_TOKENIZER_NFC_NORMALIZATION")
    self.assertEqual(annotation["region_annotation_coverage"], 1.0)
