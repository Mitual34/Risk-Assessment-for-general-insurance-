# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-06-10

### Added
- Initial public release.
- `train`, `score`, and `example` CLI sub-commands.
- Random Forest risk model with automatic numeric/categorical feature handling.
- Reproducible categorical encodings saved alongside the model.
- Risk-tier mapping (HIGH / MEDIUM / LOW) with recommended actions.
- pytest suite covering feature encoding, risk tiers, and an end-to-end
  train → score round trip.
- GitHub Actions CI across Python 3.9–3.12.

### Changed
- Restructured the original single-file script into an installable
  `risk_assessment` package with a console entry point.
