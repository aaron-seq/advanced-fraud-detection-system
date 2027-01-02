# Changelog

Changes that matter to people who use this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). There are no tagged
releases yet; the code calls itself 2.9.0.

## Unreleased

### Added

- `THIRD_PARTY_NOTICES.md`, with credit and licenses for earlier work by Sagnik
  Ghosh and Luís Fernando Torres.

### Changed

- When a model or a payment check fails, the decision is `review`.
- When a feature that a trained model needs is missing, the decision is
  `review`. The gap used to count as zero.
- When a device lookup fails, the decision is `additional_auth_required`. The
  device used to look clean instead.
- Request bodies over 5 MB get a 413.
- Validation errors no longer repeat the values you sent.
- `train_model.py --data` stops if the file doesn't exist, instead of training
  on generated data.
- Analytics keep the newest 100,000 decisions.
- The Streamlit dashboard shows only figures the API reports.
- PostgreSQL and Redis in `docker-compose.yml` listen on your own machine only.
- The standalone experiments moved to `research/`.

### Fixed

- The app starts with the comma-separated lists in `.env.example` and
  `docker-compose.yml`.
- The built wheel contains the code.
- The dashboard opens when the API is running.
- A transaction with a city and no country is scored normally.

### Removed

- The `trends` field in the analytics response, which was always the same.
- Settings that nothing read: `DEBUG`, `MAX_BATCH_SIZE`, `REQUEST_TIMEOUT`,
  `RATE_LIMIT_WINDOW` and `MODEL_RELOAD_INTERVAL`.
- Unused files: old notebooks and plots, `fraud_credit.py`,
  `model_config.yaml`, `src/advanced_fraud_detector.py` and
  `src/streaming_fraud_detector.py`. They remain in the Git history.
