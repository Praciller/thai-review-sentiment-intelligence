# Model Governance

- Selected production model: `logistic_regression`
- Selected by: validation `macro_f1` (0.5854)
- Test macro F1: 0.5720
- Test accuracy: 0.6548
- Human-review threshold: 0.70
- Low-confidence synthetic review count: 4

Macro F1 is the selection metric because each sentiment class contributes equally despite strong class imbalance. Accuracy favors the majority-heavy SVM, while macro F1 better exposes weak minority-class behavior. The test split is scored only after selection, for the selected model.

## Per-class test metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| positive | 0.4982 | 0.5704 | 0.5319 | 717 |
| negative | 0.6525 | 0.7781 | 0.7098 | 1023 |
| neutral | 0.7730 | 0.6279 | 0.6929 | 2185 |
| question | 0.2551 | 0.5747 | 0.3534 | 87 |

## Test confusion matrix summary

2627/4012 correct; largest confusion is neutral → positive (353 reviews).

## Known failure modes

- sarcasm
- slang
- code-switching
- mixed sentiment
- question-like reviews

## Transformer status

WangchanBERTa debug mode is not a benchmark; no full benchmark is claimed.

These values describe the documented held-out Wisesight baseline and synthetic routing checks; they are not business accuracy claims.
