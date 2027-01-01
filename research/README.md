# Old experiments

These scripts are from August 2025, before the service existed. They are kept
for reference. Nothing imports them, CI doesn't check them, and none of their
results should be quoted.

| File | Idea | State |
|---|---|---|
| `quantum_fraud_detector.py` | Variational quantum classifier on generated data | Uses Qiskit modules that Qiskit 1.0 removed. Its fallback is a random forest, not a quantum model |
| `graph_neural_network_fraud.py` | Graph neural network over linked transactions, on generated data | The settings in its `main()` lack a value the trainer needs, so it stops early |
| `federated_learning_fraud.py` | Several banks training one model without sharing rows, simulated | The settings in its `main()` lack values the trainer needs. Its noise step is not proven differential privacy |
| `ensemble_2025.py` | Boosted trees with SMOTE and Optuna | Resamples before cross-validation, which inflates its scores |

They need packages this project doesn't install, such as PyTorch, TensorFlow,
Qiskit and PennyLane. For training that is tested, use
[`scripts/train_model.py`](../scripts/train_model.py).
