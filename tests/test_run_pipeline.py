"""Tests para el arranque condicional del pipeline."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "jobs" / "run_pipeline.py"
SPEC = importlib.util.spec_from_file_location("finplus_pipeline_runner", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def test_serving_bundle_requires_all_artifacts(tmp_path):
    assert RUNNER.has_serving_artifacts(tmp_path) is False

    for name in RUNNER.REQUIRED_SERVING_ARTIFACTS:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    assert RUNNER.has_serving_artifacts(tmp_path) is True


def test_empty_serving_artifact_is_not_ready(tmp_path):
    for name in RUNNER.REQUIRED_SERVING_ARTIFACTS:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "scored_portfolio.json").write_text("", encoding="utf-8")

    assert RUNNER.has_serving_artifacts(tmp_path) is False
