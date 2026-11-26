# Beginner guide

## What the project predicts
The target is income. The program maps `<=50K` to 0 and `>50K` to 1.
The positive class is therefore `>50K`.

## Why use a pipeline?
A pipeline keeps preprocessing and model training together. When `.fit()` is
called on the training data, imputers, encoders and scalers learn their values
from training data only. The test data is transformed using those learned
values, avoiding data leakage.

## Why one-hot encoding?
A model cannot directly interpret text such as occupation = Sales. One-hot
encoding creates indicator columns for categories.

## Why scaling?
KNN calculates distances, and Logistic Regression benefits from numerical
features being on comparable scales. StandardScaler subtracts the training
mean and divides by the training standard deviation.

## Metric reminders
- Accuracy: fraction of all predictions that are correct.
- Precision: among predicted positive cases, fraction that are truly positive.
- Recall: among actual positive cases, fraction detected.
- F1: harmonic mean of precision and recall.
- AUC: probability/ranking interpretation of how often a positive case receives
  a higher score than a negative case.
- MCC: correlation between actual and predicted labels; 1 is perfect, 0 is
  no better than chance, and -1 is total disagreement.

## Notes before submission
Run the code yourself in BITS Virtual Lab. Inspect the actual metric CSV and
plots, write observations in your own words, add your GitHub URL, and capture
the required execution screenshot. The assignment explicitly warns against
submitting AI output unchanged.
