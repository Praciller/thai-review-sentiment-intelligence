# Model Governance

The production artifact remains TF-IDF + Logistic Regression. Selection uses macro F1 on the validation split because Wisesight is class-imbalanced and each label must contribute equally. Accuracy is secondary; it favors the majority-heavy Linear SVM despite weaker minority-class balance. The test split is scored only after selection, for the selected model, so the published test score is not also the score that chose it.

`python -m src.evaluation.model_governance` rebuilds [`reports/model_governance.md`](../reports/model_governance.md) from checked-in validation and test metrics and synthetic routing fixtures. WangchanBERTa debug mode validates the training path only; it is not a benchmark.
