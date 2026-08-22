"""Static boundary checks for the CPU-only Stage B.1R materializer."""
from pathlib import Path


def test_stage_b1r_materializer_has_no_scheduler_or_model_runner_invocation():
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_stage_b1r_artifact_materialization.py"
    source = path.read_text(encoding="utf-8")
    assert "from transformers import AutoModel" not in source
    assert "from src.models.hf_lm_wrapper import HFLMWrapper" not in source
    assert "subprocess.run" not in source
    assert '"sbatch"' not in source


def test_stage_b1r_materializer_keeps_primary_scope_and_canonical_conditions():
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_stage_b1r_artifact_materialization.py"
    source = path.read_text(encoding="utf-8")
    assert 'PRIMARY_TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")' in source
    assert '"full_kv_strict_backend"' in source
    assert '"streamingllm_strict_candidate_384"' in source
    assert '"h2o_strict_candidate_384"' in source
