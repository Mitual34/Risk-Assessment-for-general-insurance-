"""End-to-end tests for the CLI: an actual train -> score round trip."""
import json

import pandas as pd
import pytest

from risk_assessment.cli import main
from risk_assessment.data import create_sample_data


def _write_sample_csv(path, num_samples=300):
    df = create_sample_data(num_samples)
    df.to_csv(path, index=False)
    return df


def test_train_then_score_round_trip(tmp_path, capsys):
    train_csv = tmp_path / "train.csv"
    _write_sample_csv(train_csv)
    model_path = tmp_path / "model.joblib"

    # --- train ---
    main([
        "train",
        "--input-csv", str(train_csv),
        "--label-col", "had_claim",
        "--model-out", str(model_path),
    ])
    train_out = json.loads(capsys.readouterr().out.strip())
    assert train_out["status"] == "trained"
    assert model_path.exists()
    assert (tmp_path / "model.joblib.meta").exists()

    # --- score ---
    score_in = pd.read_csv(train_csv).drop(columns=["had_claim", "risk_probability"]).head(20)
    score_csv = tmp_path / "to_score.csv"
    score_in.to_csv(score_csv, index=False)
    out_csv = tmp_path / "scored.csv"

    main([
        "score",
        "--model-path", str(model_path),
        "--meta-path", str(model_path) + ".meta",
        "--input-csv", str(score_csv),
        "--output-csv", str(out_csv),
    ])
    assert out_csv.exists()
    scored = pd.read_csv(out_csv)
    assert len(scored) == 20
    assert {"policy_id", "risk_score", "actions"}.issubset(scored.columns)
    assert scored["risk_score"].between(0.0, 1.0).all()


def test_train_rejects_tiny_dataset(tmp_path):
    df = create_sample_data(5)
    csv = tmp_path / "tiny.csv"
    df.to_csv(csv, index=False)
    with pytest.raises(SystemExit) as exc:
        main([
            "train",
            "--input-csv", str(csv),
            "--label-col", "had_claim",
            "--model-out", str(tmp_path / "m.joblib"),
        ])
    assert exc.value.code == 2


def test_no_args_prints_help_and_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 0
    assert "Available commands" in capsys.readouterr().out
