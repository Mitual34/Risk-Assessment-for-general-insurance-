# Examples

The fastest way to see the toolkit in action is the built-in `example` command,
which needs no data of your own:

```bash
risk-assessment example --samples 1000
# or
python -m risk_assessment example --samples 1000
```

It will:

1. Generate a realistic synthetic insurance dataset.
2. Train a Random Forest model on it.
3. Score 50 sample policies into HIGH / MEDIUM / LOW risk tiers.
4. Print a performance summary (AUC, precision, risk distribution).

## Files produced

Running the demo writes these files to your current directory (all are
git-ignored):

| File                         | Description                          |
| ---------------------------- | ------------------------------------ |
| `example_training_data.csv`  | Labelled data used for training      |
| `example_scoring_data.csv`   | Unlabelled data that was scored      |
| `example_model.joblib`       | The trained model                    |
| `example_model.joblib.meta`  | Feature order + categorical encodings |
| `example_results.csv`        | Per-policy risk scores and actions   |

## Using your own data

```bash
# 1. Train on your labelled history
risk-assessment train \
  --input-csv your_data.csv \
  --label-col had_claim \
  --model-out model.joblib

# 2. Score new policies
risk-assessment score \
  --model-path model.joblib \
  --meta-path model.joblib.meta \
  --input-csv new_policies.csv \
  --output-csv results.csv
```

See the [project README](../README.md#input-data-format) for the expected input
schema.
