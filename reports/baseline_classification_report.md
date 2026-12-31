# Baseline Classification Reports

Candidates are compared on validation. Only the selected model is scored on test.

# Logistic Regression (validation)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| positive | 0.4952 | 0.5824 | 0.5353 | 716 |
| negative | 0.6582 | 0.7822 | 0.7149 | 1024 |
| neutral | 0.7887 | 0.6336 | 0.7027 | 2186 |
| question | 0.2792 | 0.6395 | 0.3887 | 86 |

- Accuracy: 0.6625
- Macro F1: 0.5854
- Weighted F1: 0.6692

# Linear Svm (validation)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| positive | 0.6919 | 0.3575 | 0.4715 | 716 |
| negative | 0.7546 | 0.6367 | 0.6907 | 1024 |
| neutral | 0.6945 | 0.8788 | 0.7758 | 2186 |
| question | 0.5000 | 0.0698 | 0.1224 | 86 |

- Accuracy: 0.7066
- Macro F1: 0.5151
- Weighted F1: 0.6858

# Logistic Regression (test)

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| positive | 0.4982 | 0.5704 | 0.5319 | 717 |
| negative | 0.6525 | 0.7781 | 0.7098 | 1023 |
| neutral | 0.7730 | 0.6279 | 0.6929 | 2185 |
| question | 0.2551 | 0.5747 | 0.3534 | 87 |

- Accuracy: 0.6548
- Macro F1: 0.5720
- Weighted F1: 0.6611
