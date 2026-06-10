# Risk Assessment for General Insurance

[![CI](https://github.com/Mitual34/Risk-Assessment-for-general-insurance-/actions/workflows/ci.yml/badge.svg)](https://github.com/Mitual34/Risk-Assessment-for-general-insurance-/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org/)

A small, self-contained machine-learning toolkit that estimates the **risk of a
general-insurance policy resulting in a claim**, and turns that score into a
risk tier with concrete, actionable recommendations for underwriters and loss-
prevention teams.

It trains a [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
on historical policy data, then scores new policies through a simple,
reproducible command-line interface.

---

## ✨ Features

- **Train** a model from any labelled policy CSV — numeric *and* categorical
  features are handled automatically.
- **Score** new policies and get a `risk_score ∈ [0, 1]` plus recommended
  actions per policy.
- **One-command demo** (`example`) that generates realistic synthetic data,
  trains a model, scores it, and prints a summary — no data of your own needed.
- **Reproducible** encodings: categorical mappings learned at training time are
  saved alongside the model and re-applied at scoring time.
- **Robust CLI**: clear errors for missing files/columns, tiny datasets, and
  degenerate label distributions.

## 🧠 How it works

```
 CSV ──▶ build_feature_matrix ──▶ RandomForestClassifier ──▶ risk_score ──▶ risk tier + actions
          (numeric passthrough,        (200 trees)            [0, 1]
           categorical encoding)
```

Scores are mapped to operational tiers:

| Risk score      | Tier     | Recommended actions                                         |
| --------------- | -------- | ----------------------------------------------------------- |
| `>= 0.80`       | **HIGH** | Immediate inspection · Dispatch vendor · Notify underwriting |
| `0.50 – 0.79`   | **MEDIUM** | Schedule audit · Request photos/attestation               |
| `< 0.50`        | **LOW**  | Monitor · Offer maintenance guidance                        |

## 📦 Installation

Requires **Python 3.9+**.

```bash
git clone https://github.com/Mitual34/Risk-Assessment-for-general-insurance-.git
cd Risk-Assessment-for-general-insurance-

# Option A — install as a package (gives you the `risk-assessment` command)
pip install .

# Option B — just install the dependencies and run via `python -m`
pip install -r requirements.txt
```

For development (includes the test runner):

```bash
pip install -e ".[dev]"
```

## 🚀 Quick start

Run the built-in end-to-end demo:

```bash
risk-assessment example --samples 1000
# or, without installing the package:
python -m risk_assessment example --samples 1000
```

This generates training/scoring data, trains a model, scores 50 sample
policies, and writes the results to `example_results.csv`.

## 🛠️ Usage

### Train

```bash
risk-assessment train \
  --input-csv your_data.csv \
  --label-col had_claim \
  --model-out model.joblib
```

Outputs `model.joblib` and `model.joblib.meta` (the feature order + categorical
encodings), and prints a JSON summary including AUC and precision.

### Score

```bash
risk-assessment score \
  --model-path model.joblib \
  --meta-path model.joblib.meta \
  --input-csv new_policies.csv \
  --output-csv results.csv      # optional; prints JSON to stdout if omitted
```

### Input data format

Any CSV works as long as it contains your label column for training. The
`policy_id` and `timestamp` columns are treated as metadata and excluded from
the features automatically. The synthetic demo uses this schema:

| Column              | Type        | Description                                  |
| ------------------- | ----------- | -------------------------------------------- |
| `policy_id`         | string      | Unique policy identifier (metadata)          |
| `timestamp`         | date        | Policy date (metadata)                       |
| `property_age`      | int         | Age of the insured property in years         |
| `location_risk`     | float       | Geographic risk index `[0, 1]`               |
| `previous_claims`   | int         | Count of prior claims                        |
| `construction_type` | categorical | `wood` / `concrete` / `steel` / `brick` / …  |
| `maintenance_score` | float       | Maintenance quality `[0, 1]`                 |
| `insured_value`     | float       | Sum insured                                  |
| `business_type`     | categorical | `residential` / `commercial` / `industrial` …|
| `security_score`    | float       | Security quality `[0, 1]`                    |
| `had_claim`         | 0/1         | **Label** — whether a claim occurred         |

## 🗂️ Project structure

```
.
├── src/risk_assessment/
│   ├── __init__.py        # package metadata + public API
│   ├── features.py        # build_feature_matrix: CSV -> numeric matrix
│   ├── data.py            # synthetic sample-data generator
│   ├── scoring.py         # risk score -> tier + recommended actions
│   ├── cli.py             # argparse CLI: train / score / example
│   └── __main__.py        # `python -m risk_assessment`
├── tests/                 # pytest suite (features, scoring, end-to-end CLI)
├── examples/              # usage notes for the demo command
├── .github/workflows/     # CI: lint + tests on every push
├── pyproject.toml         # packaging + console entry point
├── requirements.txt
├── LICENSE
└── README.md
```

## ✅ Development & testing

```bash
pip install -e ".[dev]"
pytest
```

The suite covers feature encoding (numeric/categorical/unseen values), the
risk-tier thresholds, and a full **train → score** round trip on synthetic data.

## 📄 License

Released under the [MIT License](LICENSE).

> **Note:** This project is for educational/demonstration purposes. The model is
> trained on synthetic data and is **not** intended for production underwriting
> decisions without proper validation, governance, and fairness review.
