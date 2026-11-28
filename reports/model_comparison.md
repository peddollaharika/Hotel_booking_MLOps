## Model comparison (train / cross-validation only)

| model | cv_score | train_score | gap | train_accuracy | size_mb | train_time_s | latency_ms |
|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.8276 | 0.8333 | 0.0057 | 0.7911 | 0.0053 | 3.5054 | 14.4034 |
| DecisionTree | 0.8446 | 0.8749 | 0.0304 | 0.8193 | 0.0240 | 2.0696 | 18.9007 |
| RandomForest | 0.8754 | 0.9406 | 0.0651 | 0.8574 | 18.8020 | 11.0942 | 75.5318 |
| HistGradientBoosting | 0.8794 | 0.9134 | 0.0340 | 0.8474 | 0.3125 | 6.7203 | 24.7622 |

**Champion: HistGradientBoosting**
