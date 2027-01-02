# Architecture

How a request becomes a decision, and where to change each step. What isn't
built yet is listed under [Known limits](../../README.md#known-limits) in the
README.

## One request

```mermaid
sequenceDiagram
    participant C as Client
    participant A as app/main.py
    participant S as FraudDetectionService
    participant B as FraudDetectionBlock

    C->>A: POST /api/v1/detect-fraud
    A->>A: Rate limit, body size, CORS, host, input and token checks
    A->>S: Transaction, with headers from the live request
    S->>B: detect_fraud() in a worker thread
    B->>B: User profile (always new today)
    B->>B: Device fingerprint and risk
    B->>B: Payment checks
    B->>B: Model probabilities
    B->>B: Behaviour score
    B->>B: Weighted score, then decision
    B-->>S: FraudDetectionResult
    S->>S: Record it for analytics
    S-->>A: Result as a dict
    A-->>C: TransactionResponse
```

The steps in the block run one after another. Batch requests use the thread
pool, one transaction per task.

## Layers

| Layer | Where | Rule |
|---|---|---|
| Web | `app/main.py`, `app/core/`, `app/utils/`, `app/models/` | Translates HTTP. No detection logic |
| Adapters | `app/services/fraud_detection_service.py` | Loads models and connects `src/` to the app |
| Detection | `src/block/`, `src/fraud_detection/` | No imports from `app/`, no network, no database |
| Training | `src/training/`, `scripts/train_model.py` | Writes the files that the adapter loads |
| Measurement | `src/analytics/`, `src/telemetry/` | Counters in memory. The Prometheus part isn't switched on |

`FraudDetectionBlock` gets everything it needs through its constructor. The
`Protocol` classes at the top of
[`fraud_detection_block.py`](../../src/block/fraud_detection_block.py) say what
each part must provide, so you can swap one out, or use a fake in a test,
without touching the block.

## The score

`score = 100 × (0.25 device + 0.25 payment + 0.40 model + 0.10 behaviour)`

When the models' probabilities have a standard deviation under 0.1 the score
goes up by 10%, and when it is over 0.3 it goes down by 10%. A single model
counts as agreement. The result is capped at 100. These weights and the
decision thresholds are in `FraudDetectionConfig`. The weights inside the
payment and device scores are in their own modules.

The payment check also works out how strong an extra check should be, from a
one-time code to a manual review. The API doesn't return that yet.

## When something fails

| What fails | What happens |
|---|---|
| A model, the payment checks, or anything unexpected | `review`, with the cause in the server log |
| A feature the trained model needs is missing, or far outside the training range | `review` |
| Any part of the device check | `additional_auth_required` |
| Model files missing, broken or incomplete at startup | The built-in rule is used, and health says `"trained": false` |
| Redis or the database | Scoring continues, and health says `degraded` |

## From training to serving

`train_model.py` writes the models, `scaler.joblib`, `feature_names.joblib` and
`metrics.json` to one folder. The API loads that folder once, at startup, and
refuses it if the scaler or the feature names are missing. Serving applies the
saved scaler and column order, because a mismatch gives a confident wrong
number instead of an error.

## Where to add things

- **User history:** implement `UserProfileRepository` and use it in place of
  `InMemoryUserProfileRepository` in `FraudDetectionService.__init__`. Something also has to save a profile
  after each decision, which no code does today.
- **Location or IP reputation:** replace the placeholder methods of
  `NetworkContextCollector` in
  [`attribute_collector.py`](../../src/fraud_detection/device_fingerprinting/attribute_collector.py).
- **Metrics:** call `setup_metrics()` at startup and serve
  `generate_metrics()`. The block's metric names don't match the ones in
  `src/telemetry/metrics.py` yet.
