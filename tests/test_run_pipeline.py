"""Tests de las fases condicionales del pipeline."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "jobs" / "run_pipeline.py"
SPEC = importlib.util.spec_from_file_location("finplus_pipeline_runner", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def _write_gold(gold_dir: Path) -> None:
    for name in RUNNER.REQUIRED_GOLD_ARTIFACTS:
        folder = gold_dir / name
        folder.mkdir(parents=True)
        (folder / "_SUCCESS").write_text("", encoding="utf-8")
    (gold_dir / "_finplus_schema_version").write_text(
        RUNNER.GOLD_SCHEMA_VERSION, encoding="utf-8"
    )


def _write_serving(serving_dir: Path) -> None:
    serving_dir.mkdir(parents=True)
    for name in RUNNER.REQUIRED_SERVING_ARTIFACTS:
        (serving_dir / name).write_text("{}", encoding="utf-8")
    (serving_dir / "_finplus_serving_version").write_text(
        RUNNER.SERVING_SCHEMA_VERSION, encoding="utf-8"
    )


def test_artifact_checks_require_gold_model_and_serving(tmp_path):
    gold_dir = tmp_path / "gold"
    serving_dir = tmp_path / "serving"
    model_path = tmp_path / "model.pt"
    assert RUNNER.has_gold_artifacts(gold_dir) is False
    assert RUNNER.has_model_checkpoint(model_path) is False
    assert RUNNER.has_serving_artifacts(serving_dir) is False

    _write_gold(gold_dir)
    _write_serving(serving_dir)
    model_path.write_bytes(b"checkpoint")
    assert RUNNER.has_gold_artifacts(gold_dir) is True
    assert RUNNER.has_model_checkpoint(model_path) is True
    assert RUNNER.has_serving_artifacts(serving_dir) is True


def test_complete_artifacts_skip_all_jobs(monkeypatch, tmp_path):
    gold_dir = tmp_path / "gold"
    serving_dir = tmp_path / "serving"
    model_path = tmp_path / "model.pt"
    _write_gold(gold_dir)
    _write_serving(serving_dir)
    model_path.write_bytes(b"checkpoint")
    monkeypatch.setattr(RUNNER, "GOLD_DIR", gold_dir)
    monkeypatch.setattr(RUNNER, "SERVING_DIR", serving_dir)
    monkeypatch.setattr(RUNNER, "MODEL_PATH", model_path)
    calls = []
    monkeypatch.setattr(RUNNER, "_run_job", lambda *args: calls.append(args))

    RUNNER.run_pipeline()

    assert calls == []


def test_missing_gold_and_model_trigger_etl_and_one_training_job(monkeypatch, tmp_path):
    monkeypatch.setattr(RUNNER, "GOLD_DIR", tmp_path / "gold")
    monkeypatch.setattr(RUNNER, "SERVING_DIR", tmp_path / "serving")
    monkeypatch.setattr(RUNNER, "MODEL_PATH", tmp_path / "model.pt")
    calls = []
    monkeypatch.setattr(RUNNER, "_run_job", lambda *args: calls.append(args))

    RUNNER.run_pipeline()

    assert calls == [("01_spark_etl.py",), ("03_lite_model.py",)]


def test_existing_model_is_not_retrained_when_serving_is_missing(monkeypatch, tmp_path):
    gold_dir = tmp_path / "gold"
    _write_gold(gold_dir)
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"checkpoint")
    monkeypatch.setattr(RUNNER, "GOLD_DIR", gold_dir)
    monkeypatch.setattr(RUNNER, "SERVING_DIR", tmp_path / "serving")
    monkeypatch.setattr(RUNNER, "MODEL_PATH", model_path)
    calls = []
    monkeypatch.setattr(RUNNER, "_run_job", lambda *args: calls.append(args))

    RUNNER.run_pipeline()

    assert calls == [("03_lite_model.py",)]


def test_retraining_requires_explicit_flag(monkeypatch, tmp_path):
    gold_dir = tmp_path / "gold"
    _write_gold(gold_dir)
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"checkpoint")
    monkeypatch.setattr(RUNNER, "GOLD_DIR", gold_dir)
    monkeypatch.setattr(RUNNER, "SERVING_DIR", tmp_path / "serving")
    monkeypatch.setattr(RUNNER, "MODEL_PATH", model_path)
    calls = []
    monkeypatch.setattr(RUNNER, "_run_job", lambda *args: calls.append(args))

    RUNNER.run_pipeline(force_train=True)

    assert calls == [("03_lite_model.py", "--train")]
