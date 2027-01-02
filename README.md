# Advanced Fraud Detection System

[![CI](https://github.com/aaron-seq/advanced-fraud-detection-system/actions/workflows/ci.yml/badge.svg)](https://github.com/aaron-seq/advanced-fraud-detection-system/actions/workflows/ci.yml)
[![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11_to_3.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A FastAPI service that scores a card transaction from 0 to 100 and says what to
do with it: approve it, ask for another check, or send it to a person. It comes
with a training pipeline that splits data by time and reports
precision-recall, not accuracy.

It is for developers and students who want a fraud scoring service they can
read end to end. It is a reference project, not a product: no one has measured
it on real payments.

[Quick start](#quick-start) ·
[How a score is made](#how-a-score-is-made) ·
[API](#api) ·
[Training](#training) ·
[Configuration](#configuration) ·
[Troubleshooting](#troubleshooting) ·
[Limits](#known-limits) ·
[Contributing](CONTRIBUTING.md)

## Quick start

You need Python 3.11, 3.12 or 3.13. No database, Redis or dataset is required.
The commands are for a Bash shell. On Windows, use Git Bash or WSL.

```bash
git clone https://github.com/aaron-seq/advanced-fraud-detection-system.git
cd advanced-fraud-detection-system

python -m venv .venv
source .venv/bin/activate        # Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt

cp .env.example .env
python -c "import secrets; print('SECRET_KEY=' + secrets.token_urlsafe(32))" >> .env

uvicorn app.main:app
```

The key signs the access tokens. Without one the app makes a new key each time
it starts, so a token made in another terminal would be refused. A token lasts
30 minutes.

In a second terminal, with the same environment active, make a token and score
a transaction:

```bash
TOKEN=$(python -c "from app.core.security import create_access_token; print(create_access_token('user_1'))")

curl -X POST http://127.0.0.1:8000/api/v1/detect-fraud \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
        "transaction_id": "txn_1",
        "amount": 4200.0,
        "transaction_type": "purchase",
        "transaction_country": "US",
        "transaction_city": "New York",
        "features": {"V1": -1.36, "V2": 0.07, "V3": 2.53, "Amount": 149.62}
      }'
```

The main fields of the answer:

```json
{
  "transaction_id": "txn_1",
  "decision": "approve",
  "is_fraud": false,
  "fraud_probability": 0.22,
  "risk_score": 31.0,
  "risk_level": "medium"
}
```

Interactive API docs are at <http://127.0.0.1:8000/api/docs>.

> [!NOTE]
> Out of the box the model part of the score is a simple rule, not a trained
> model, and `/api/v1/health` says so with `"trained": false`. See
> [Training](#training) to replace it.

<details>
<summary><b>Run it with Docker, PostgreSQL and Redis</b></summary>

```bash
cp .env.example .env
python -c "import secrets; print('SECRET_KEY=' + secrets.token_urlsafe(32))" >> .env
docker compose up --build
```

The API listens on port 8000. Compose runs it with `ENVIRONMENT=production`,
which turns off `/api/docs` and makes `SECRET_KEY` required. Your network can
reach port 8000, but not PostgreSQL or Redis.

From `.env`, Compose reads only `SECRET_KEY` and `POSTGRES_PASSWORD`. Change
other settings in `docker-compose.yml`.

</details>

<details>
<summary><b>Open the dashboard</b></summary>

```bash
pip install -r requirements-dev.txt
API_TOKEN=$TOKEN streamlit run dashboard/streamlit_app.py
```

It shows the decisions the running API has recorded and has a form for testing
one transaction. If the API isn't on port 8000, set `API_BASE_URL` too.
`dashboard/app.py` is a separate design demo with random numbers, and says so
on the page.

</details>

## How a score is made

```mermaid
flowchart LR
    R[Request] --> M[Rate limit, size and host checks]
    M --> A[Token and input validation]
    A --> B[FraudDetectionBlock]
    B --> D["Device, 25%"]
    B --> P["Payment, 25%"]
    B --> L["Model, 40%"]
    B --> H["Behaviour, 10%"]
    D & P & L & H --> S[Score 0 to 100]
    S --> O[Decision]
```

| Signal | What it looks at today | Code |
|---|---|---|
| Device | Request headers: signs of automation tools and proxies | `src/fraud_detection/device_fingerprinting/` |
| Payment | Amount, device risk and whether a location was sent. Its history checks have nothing to compare yet | `src/fraud_detection/payment_validation/` |
| Model | Trained models in `MODEL_PATH`, or else a rule based on the size of `V1` to `V28` | `app/services/fraud_detection_service.py` |
| Behaviour | A fixed medium value, because no user history is stored yet | `src/block/fraud_detection_block.py` |

The weighted sum goes up by 10% when the models agree, and a single model
always agrees with itself. That is how the example above reaches 31.

| Score | Decision |
|---|---|
| Below 50 | `approve` |
| 50 to 69 | `additional_auth_required` |
| 70 to 89 | `review` |
| 90 and above | `deny` |

A failure is never turned into an approval. If the device check fails, the
decision is `additional_auth_required`. If anything else fails while scoring, it
is `review`.

`src/` holds the detection logic and never imports from `app/`, so you can test
it without a web server. [ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md)
has the details.

## API

| Method | Path | Token | Purpose |
|---|---|---|---|
| `GET` | `/` | No | Is the service up |
| `GET` | `/api/v1/health` | No | State of the database, cache and model |
| `POST` | `/api/v1/detect-fraud` | Yes | Score one transaction |
| `POST` | `/api/v1/detect-fraud/batch` | Yes | Score up to 1,000 transactions |
| `GET` | `/api/v1/analytics/dashboard-data` | Yes | Decisions this process has recorded |

The health check returns 200 with `"status": "degraded"` when a part is down,
so you can see which one. Without Redis it reads `degraded`, and scoring still
works.

There is no login endpoint. Your own backend makes the tokens with
`create_access_token`, and a token's holder can score for any `user_id`.

## Training

```bash
# With the real dataset, which you download yourself
python scripts/train_model.py --data data/creditcard.csv --output models/

# With generated data, to try the pipeline
python scripts/train_model.py --output models/
```

Restart the API and `/api/v1/health` shows `"trained": true`. A trained model
needs all of `V1` to `V28` and `Amount` in `features`. If any is missing, as in
the quick start's example, the decision is `review`. So is a value far outside
anything the model was trained on.

The dataset is [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
from the Machine Learning Group at ULB: 284,807 card transactions from two days
in September 2013, of which 492 (0.172%) are fraud. Its licence is on that
page. It is not included here.

> [!IMPORTANT]
> Results on generated data show that the pipeline works. They say nothing
> about real fraud. In `metrics.json`, `is_real_data` is false for generated
> data and true for any file you pass with `--data`.

<details>
<summary><b>How the evaluation avoids flattering itself</b></summary>

- **It splits by time.** Every validation row comes after every training row,
  and every test row after those. A random split would let the model learn from
  the future. `temporal_split` checks this on every run.
- **It fits the scaler on training rows only.** Otherwise the test data leaks
  into training. Two tests guard this.
- **It weights the rare class instead of inventing rows**, so no copy of a
  fraud can land on both sides of a split.
- **It reports no accuracy.** At 0.172% fraud, calling everything legitimate is
  99.83% accurate and catches nothing. The main figure is average precision,
  shown next to what a random scorer would get.
- **It counts money.** `cost.net_savings` weighs each fraud by its amount and
  charges for each false alarm, so it can be negative.
- **It picks the threshold on validation data** and applies it unchanged to the
  test data.

</details>

<details>
<summary><b>A full run on generated data</b></summary>

`python scripts/train_model.py --output models/` on 2 January 2027, with Python
3.13 and the pinned packages. 284,807 generated rows, of which 492 are fraud.
The test part has 56,962 rows and 99 frauds.

| Model | Average precision | ROC-AUC | Precision | Recall | Net savings |
|---|---|---|---|---|---|
| Logistic regression | 0.796 | 0.889 | 0.309 | 0.808 | 6,733 |
| Random forest | 0.780 | 0.887 | 0.506 | 0.788 | 6,768 |

A random scorer would get an average precision of 0.0017. Installing the `ml`
extra adds a gradient boosting model to the comparison.

</details>

> [!WARNING]
> Model files are Python pickles, and loading one runs code. Point `MODEL_PATH`
> only at files you made.

## Configuration

Settings come from environment variables or `.env`.
[.env.example](.env.example) lists the ones you're likely to change.

| Variable | Default | Notes |
|---|---|---|
| `ENVIRONMENT` | `development` | `production` turns off `/api/docs` and requires `SECRET_KEY` |
| `SECRET_KEY` | new on each start | At least 32 characters |
| `DATABASE_URL` | a local SQLite file | Needs an async driver |
| `REDIS_URL` | `redis://localhost:6379/0` | Optional |
| `MODEL_PATH` | `./models` | Empty folder means the built-in rule is used |
| `ALLOWED_HOSTS` | `localhost,127.0.0.1` | Any other `Host` gets a 400 |
| `RATE_LIMIT_REQUESTS` | `100` | Per client, per minute, per worker process |
| `TRUST_PROXY_HEADERS` | `false` | Turn on only behind a proxy that overwrites `X-Forwarded-For` |

## Troubleshooting

| What you see | Why | Fix |
|---|---|---|
| 401 on every request | The token is over 30 minutes old, or was made with a different key | Make a new token. If that doesn't help, set `SECRET_KEY` in `.env` and restart |
| 413 | The request body is over 5 MB | Send smaller batches |
| `review` for every transaction after training | The request lacks some of the features the model needs | Send `V1` to `V28` and `Amount` |
| 400 `Invalid host header` | The host name isn't allowed | Add it to `ALLOWED_HOSTS` |
| `SECRET_KEY must be at least 32 characters` | The key is too short | Use the command in the quick start |
| Health says `degraded` | Usually Redis isn't running | Scoring still works. Start Redis to clear it |
| Health says `"trained": false` after training | `MODEL_PATH` isn't the folder you trained into, or `scaler.joblib` or `feature_names.joblib` is missing | Look for a warning in the startup log |
| 429 | More than 100 requests in a minute | Wait, or raise `RATE_LIMIT_REQUESTS` |

## Known limits

- **No accuracy on real payments is known.** No run on the real dataset is
  recorded in this repository.
- **No user history is stored.** Every user looks new, so the behaviour signal
  and the checks against past devices, places and amounts add almost the same to
  every score.
- **`transaction_type` and `currency` don't affect the score.** 5,000 counts as
  a medium amount in any currency.
- **The API can't reach `deny` yet.** With no history and headers only, the
  highest score we could produce was 76.5, and `deny` starts at 90. Risky
  transactions come back as `review`.
- **Location, VPN, Tor and IP reputation checks are placeholders.** They return
  fixed values until someone connects a provider.
- **The database and Redis are connected and health checked, but nothing is
  saved in them.** Analytics live in memory and restart from zero.
- **Rate limits and analytics are per process.** The Docker image runs four
  workers, so each keeps its own count.
- **Prometheus metrics are defined but not exposed.** There is no `/metrics`
  endpoint.
- **The threshold chosen in training isn't used when serving.** The model's
  probability goes into the weighted score above.

## Roadmap

1. Store user history, so the behaviour signal and `deny` start to work.
2. Connect a location and IP reputation provider.
3. Expose the Prometheus metrics.
4. Share rate limits between workers through Redis.
5. Publish an evaluation on the real dataset.

## Project layout

```
app/          FastAPI service: routes, tokens, settings, model loading
src/          Detection logic, training and evaluation. No web code
dashboard/    Streamlit dashboard, plus a demo page with random numbers
scripts/      train_model.py
tests/        unit, integration and performance tests
docs/         Architecture notes
research/     Old experiments. Not maintained, not part of the service
```

## Contributing and security

[CONTRIBUTING.md](CONTRIBUTING.md) gets you from a clone to passing tests.
Please report security problems privately, as [SECURITY.md](SECURITY.md)
describes, not in a public issue.

## License

[MIT](LICENSE). Made by [Aaron Emmanuel Xavier Sequeira](https://github.com/aaron-seq).

Earlier versions included work by Sagnik Ghosh and Luís Fernando Torres. Their
licenses are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
