from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from scripts import run_stage_b3_strict_kv_preflight as runner
from src.stage_b3 import runtime_artifact_consumer as consumer


class GuardedTokenizer:
    eos_token_id = 2

    def __init__(self) -> None:
        self.render_calls = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.render_calls += 1
        assert tokenize is False
        assert add_generation_prompt is True
        return f"<chat>{messages[0]['content']}</chat>"

    def __call__(self, *args, **kwargs):
        raise AssertionError("base tokenizer encode path must never be called")

    def decode(self, token_ids, **kwargs):
        return "decoded"


class StageB3ArtifactConsumerTest(unittest.TestCase):
    def test_frozen_token_adapter_never_calls_base_encode(self):
        base = GuardedTokenizer()
        adapter = consumer.FrozenTokenArtifactTokenizer(base)
        prompt = "sealed prompt"
        rendered = f"<chat>{prompt}</chat>"
        adapter.bind(
            prompt=prompt,
            token_ids=[11, 12, 13],
            rendered_prompt_sha256=consumer.sha256_text(rendered),
        )
        self.assertEqual(adapter.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        ), rendered)
        encoded = adapter(rendered, return_tensors="pt", truncation=False)
        self.assertEqual(encoded["input_ids"].tolist(), [[11, 12, 13]])
        self.assertEqual(base.render_calls, 1)

    def test_logical_artifact_hashes_are_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            prompt_path = temporary_path / "prompt.txt"
            token_path = temporary_path / "tokens.json"
            prompt_path.write_text("immutable prompt", encoding="utf-8")
            token_ids = [1, 2, 3, 4]
            token_path.write_text(json.dumps(token_ids), encoding="utf-8")
            row = {
                "prompt_artifact_path": str(prompt_path),
                "token_artifact_path": str(token_path),
                "prompt_text_sha256": consumer.sha256_text("immutable prompt"),
                "token_ids_sha256": consumer.sha256_object(token_ids),
                "token_file_sha256": consumer.sha256_file(token_path),
                "prompt_token_count": 4,
            }
            self.assertEqual(consumer.load_logical_artifact(row)["token_ids"], token_ids)
            row["token_ids_sha256"] = "wrong"
            with self.assertRaisesRegex(consumer.RuntimeContractError, "token IDs hash mismatch"):
                consumer.load_logical_artifact(row)

    def test_raw_and_normalized_gold_hashes_remain_distinct(self):
        raw_gold = "two   spaces and a trailing space "
        normalized_gold = "two spaces and a trailing space"
        self.assertNotEqual(consumer.sha256_text(raw_gold), consumer.sha256_text(normalized_gold))

    def test_runtime_modules_do_not_import_dynamic_artifact_builders(self):
        forbidden_roots = (
            "src.prompt_baselines",
            "src.profiles",
            "src.stage_b",
            "rank_bm25",
        )
        for module in (consumer, runner):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            imported = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.append(node.module)
            self.assertFalse(any(
                name == root or name.startswith(root + ".")
                for name in imported
                for root in forbidden_roots
            ))

    def test_policy_kwargs_bind_only_frozen_primary_parameters(self):
        token_ids = [7, 8]
        streaming = runner._policy_kwargs({
            "policy_name": consumer.EXPECTED_POLICIES[1],
            "backend_kv_budget_argument": 384,
            "policy_configuration": {"sink_size": 4},
        }, token_ids)
        self.assertEqual(streaming, {
            "kv_budget": 384,
            "expected_prompt_token_ids": token_ids,
            "sink_size": 4,
        })
        h2o = runner._policy_kwargs({
            "policy_name": consumer.EXPECTED_POLICIES[2],
            "backend_kv_budget_argument": 384,
            "prefill_mode": consumer.PAPER_STYLE_FULL_PROMPT,
            "policy_configuration": {
                "heavy_budget": 192,
                "recent_budget": 192,
                "record_retained_positions": True,
            },
        }, token_ids)
        self.assertEqual(h2o["h2o_prefill_mode"], consumer.PAPER_STYLE_FULL_PROMPT)
        self.assertIs(h2o["allow_legacy_h2o_prefill"], False)
        self.assertEqual(h2o["heavy_budget"], h2o["recent_budget"])
        self.assertEqual(h2o["heavy_budget"], 192)

        h2o_checks = {
            "cache_length_within_budget": True,
            "attention_score_nonempty": True,
            "attention_score_finite": True,
            "attention_score_nonzero": True,
            "attention_score_has_variance": True,
            "heavy_selection_not_zero_tie": False,
            "paper_style_prefill_valid": True,
            "h2o_prefill_mode": consumer.PAPER_STYLE_FULL_PROMPT,
            "h2o_prefill_fallback_used": False,
            "compression_triggered": False,
        }
        runner._validate_result(consumer.EXPECTED_POLICIES[2], SimpleNamespace(policy_checks=h2o_checks))
        h2o_checks["compression_triggered"] = True
        with self.assertRaisesRegex(runner.StageB3RuntimeError, "H2O score/cache/prefill"):
            runner._validate_result(consumer.EXPECTED_POLICIES[2], SimpleNamespace(policy_checks=h2o_checks))


if __name__ == "__main__":
    unittest.main()
