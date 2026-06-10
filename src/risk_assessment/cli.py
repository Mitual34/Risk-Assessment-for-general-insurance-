"""Command-line interface: ``train``, ``score`` and ``example`` sub-commands."""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from .data import create_sample_data
from .features import build_feature_matrix
from .scoring import recommend_actions

warnings.filterwarnings("ignore")

PROG_NAME = "risk-assessment"


def train_command(args):
    path = Path(args.input_csv)
    if not path.exists():
        print(f"ERROR: input file not found: {path}", file=sys.stderr)
        sys.exit(2)

    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"ERROR: Could not read CSV file: {e}", file=sys.stderr)
        sys.exit(2)

    if args.label_col not in df.columns:
        print(f"ERROR: label column '{args.label_col}' missing. Available columns: {list(df.columns)}", file=sys.stderr)
        sys.exit(2)

    if len(df) < 10:
        print("ERROR: Insufficient data for training (need at least 10 samples)", file=sys.stderr)
        sys.exit(2)

    df = df.copy()
    df["_label"] = df[args.label_col].astype(int)

    # Check label distribution
    positive_count = df["_label"].sum()
    if positive_count == 0:
        print("WARNING: No positive samples in training data", file=sys.stderr)
    elif positive_count < 5:
        print(f"WARNING: Very few positive samples ({positive_count})", file=sys.stderr)

    feature_columns = [c for c in df.columns if c not in (args.label_col, "policy_id", "timestamp")]
    X, feature_order, cat_maps = build_feature_matrix(df[feature_columns])
    y = df["_label"].values

    strat = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X.values, y, test_size=0.2, random_state=42, stratify=strat)
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    try:
        probs = clf.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else None
        prec = float(precision_score(y_test, (probs > 0.5).astype(int))) if len(np.unique(y_test)) > 1 else None
    except Exception as e:
        print(f"WARNING: Could not compute metrics: {e}", file=sys.stderr)
        auc = None
        prec = None

    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, str(out_path))
    meta = {"feature_order": feature_order, "cat_maps": cat_maps}
    joblib.dump(meta, str(out_path) + ".meta")

    print(json.dumps({
        "status": "trained",
        "model_path": str(out_path),
        "meta_path": str(out_path) + ".meta",
        "metrics": {"auc": auc, "precision": prec},
        "training_samples": len(df),
        "positive_samples": int(positive_count)
    }, default=str))


def score_command(args):
    model_path = Path(args.model_path)
    meta_path = Path(args.meta_path)
    if not model_path.exists() or not meta_path.exists():
        print("ERROR: model or meta file not found", file=sys.stderr)
        sys.exit(2)

    input_path = Path(args.input_csv)
    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        sys.exit(2)

    try:
        clf = joblib.load(str(model_path))
        meta = joblib.load(str(meta_path))
        df = pd.read_csv(args.input_csv)
    except Exception as e:
        print(f"ERROR: Could not load model or data: {e}", file=sys.stderr)
        sys.exit(2)

    feature_order = meta.get("feature_order", [])
    cat_maps = meta.get("cat_maps", {})

    if "policy_id" not in df.columns:
        ids = pd.Series(range(len(df)))
        print("WARNING: No policy_id column found, using index as policy_id", file=sys.stderr)
    else:
        ids = df["policy_id"]

    X_df, _, _ = build_feature_matrix(df, feature_cols=feature_order, cat_maps=cat_maps)
    for c in feature_order:
        if c not in X_df.columns:
            X_df[c] = 0.0
    X_df = X_df[feature_order]

    probs = clf.predict_proba(X_df.values)[:, 1] if hasattr(clf, "predict_proba") else clf.predict(X_df.values)
    out = []
    for pid, p in zip(ids, probs):
        score = float(np.clip(p, 0.0, 1.0))
        _, actions = recommend_actions(score)
        out.append({"policy_id": None if pd.isna(pid) else pid, "risk_score": score, "actions": actions})

    out_df = pd.DataFrame(out)
    if args.output_csv:
        out_df.to_csv(args.output_csv, index=False)
        print(f"Saved {len(out_df)} rows to {args.output_csv}")
    else:
        print(out_df.to_json(orient="records"))


def example_command(args):
    """Create example data, train a model, and score it to demonstrate the workflow."""
    print(" Creating example risk prevention model...")

    # Create sample data
    print("📊 Generating sample insurance data...")
    df = create_sample_data(args.samples)

    # Save training data
    training_file = "example_training_data.csv"
    df.to_csv(training_file, index=False)
    print(f" Saved {len(df)} training samples to {training_file}")

    # Create scoring data (without labels)
    scoring_data = df.drop(columns=['had_claim', 'risk_probability']).sample(50)
    scoring_file = "example_scoring_data.csv"
    scoring_data.to_csv(scoring_file, index=False)
    print(f" Saved {len(scoring_data)} scoring samples to {scoring_file}")

    # Train the model
    print(" Training Random Forest model...")
    df_train = pd.read_csv(training_file)
    df_train["_label"] = df_train["had_claim"].astype(int)

    feature_columns = [c for c in df_train.columns if c not in ("had_claim", "policy_id", "timestamp", "risk_probability")]
    X, feature_order, cat_maps = build_feature_matrix(df_train[feature_columns])
    y = df_train["_label"].values

    X_train, X_test, y_train, y_test = train_test_split(X.values, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    # Evaluate
    probs = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    prec = precision_score(y_test, (probs > 0.5).astype(int))

    # Save model
    model_file = "example_model.joblib"
    meta_file = "example_model.joblib.meta"
    joblib.dump(clf, model_file)
    meta = {"feature_order": feature_order, "cat_maps": cat_maps}
    joblib.dump(meta, meta_file)
    print(f" Saved model to {model_file} and {meta_file}")

    # Score the data
    print("🔮 Scoring sample policies...")
    X_score, _, _ = build_feature_matrix(scoring_data, feature_cols=feature_order, cat_maps=cat_maps)
    for c in feature_order:
        if c not in X_score.columns:
            X_score[c] = 0.0
    X_score = X_score[feature_order]

    scoring_probs = clf.predict_proba(X_score.values)[:, 1]
    results = []
    for pid, p in zip(scoring_data['policy_id'], scoring_probs):
        score = float(np.clip(p, 0.0, 1.0))
        risk_level, actions = recommend_actions(score)
        results.append({
            "policy_id": pid,
            "risk_score": score,
            "risk_level": risk_level,
            "actions": actions
        })

    results_df = pd.DataFrame(results)
    results_file = "example_results.csv"
    results_df.to_csv(results_file, index=False)
    print(f" Saved scoring results to {results_file}")

    # Display summary
    print("\n" + "=" * 60)
    print("📈 EXAMPLE MODEL SUMMARY")
    print("=" * 60)
    print(f"Training samples: {len(df)}")
    print(f"Positive cases (claims): {df['had_claim'].sum()} ({df['had_claim'].mean():.1%})")
    print(f"Model performance - AUC: {auc:.3f}, Precision: {prec:.3f}")
    print("\nRisk distribution in scored policies:")
    risk_counts = results_df['risk_level'].value_counts()
    for level in ['HIGH', 'MEDIUM', 'LOW']:
        count = risk_counts.get(level, 0)
        print(f"  {level}: {count} policies ({count / len(results_df):.1%})")

    print("\n📁 Files created:")
    print(f"  {training_file} - Training data")
    print(f"  {scoring_file} - Data to score")
    print(f"  {model_file} - Trained model")
    print(f"  {meta_file} - Model metadata")
    print(f"  {results_file} - Risk assessment results")

    print("\n Next steps:")
    print(f"  1. Review {results_file} to see risk assessments")
    print(f"  2. Use your own data: {PROG_NAME} train --input-csv your_data.csv --label-col claim_flag --model-out your_model.joblib")
    print(f"  3. Score new policies: {PROG_NAME} score --model-path your_model.joblib --meta-path your_model.joblib.meta --input-csv new_policies.csv")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG_NAME,
        description="Train/score a simple risk prevention model",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="cmd", help="Available commands")

    # Train subcommand
    train_parser = subparsers.add_parser("train", help="Train model from CSV")
    train_parser.add_argument("--input-csv", required=True, help="CSV with features and label")
    train_parser.add_argument("--label-col", required=True, help="Name of binary label column (0/1)")
    train_parser.add_argument("--model-out", required=True, help="Output path for model (joblib)")
    train_parser.set_defaults(func=train_command)

    # Score subcommand
    score_parser = subparsers.add_parser("score", help="Score CSV using saved model")
    score_parser.add_argument("--model-path", required=True, help="Path to saved model (.joblib)")
    score_parser.add_argument("--meta-path", required=True, help="Path to meta file (.joblib.meta)")
    score_parser.add_argument("--input-csv", required=True, help="CSV to score (policy_id optional)")
    score_parser.add_argument("--output-csv", required=False, help="Optional output CSV for results")
    score_parser.set_defaults(func=score_command)

    # Example subcommand
    example_parser = subparsers.add_parser("example", help="Create example model with sample data")
    example_parser.add_argument("--samples", type=int, default=1000, help="Number of sample records to generate (default: 1000)")
    example_parser.set_defaults(func=example_command)

    return parser


def _force_utf8_output():
    """Make stdout/stderr UTF-8 so emoji in messages never crash the program.

    On Windows the default console codepage (cp1252) cannot encode the emoji
    used in the ``example`` summary, which would otherwise raise a
    UnicodeEncodeError. ``reconfigure`` is a no-op-safe best effort.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):  # pragma: no cover - defensive
                pass


def main(argv=None):
    _force_utf8_output()
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)

    # If no args provided, show help
    if not argv:
        parser.print_help()
        print("\nExamples:")
        print(f"  {PROG_NAME} example --samples 500")
        print(f"  {PROG_NAME} train --input-csv data.csv --label-col had_claim --model-out model.joblib")
        print(f"  {PROG_NAME} score --model-path model.joblib --meta-path model.joblib.meta --input-csv new_policies.csv")
        sys.exit(0)

    args = parser.parse_args(argv)

    if hasattr(args, 'func'):
        try:
            args.func(args)
        except KeyboardInterrupt:
            print("\nOperation cancelled by user", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"Unexpected error: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
