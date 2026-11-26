# Adult Income Classification - Machine Learning Assignment 2

## a. Problem statement
This project implements and compares five supervised classification algorithms
to predict whether a person's annual income is `<=50K` or `>50K` using census
information. The same training and test partitions are used for every model.

## b. Dataset description
- **Dataset:** Adult / Census Income
- **Source:** UCI Machine Learning Repository
- **URL:** https://archive.ics.uci.edu/dataset/2/adult
- **Target:** `income`
- **Input features:** 14
- **Records in the downloaded `adult.data` file:** approximately 32,561 before duplicate removal (the full UCI collection also includes a separate test file).
- **Task:** Binary classification
- **Missing values:** The source represents missing categorical values using `?`.
  These are converted to missing values and imputed in the preprocessing pipeline.
- **Class imbalance:** The target distribution is printed by the program before
  training. Stratified splitting preserves the class proportions.

The dataset contains six numerical features and eight categorical features.

## c. GitHub Repository Link
Add your own public GitHub repository URL here after creating and pushing the
project. Do not submit this placeholder.

## d. Models used and evaluation
The project trains:
1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest

For each model, the program calculates Accuracy, ROC AUC, Precision, Recall,
F1-score and Matthews Correlation Coefficient (MCC).

### Model comparison table
After running the program, copy the values from `outputs/model_comparison.csv`
into the table below. Do not invent or estimate results.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Run program | Run program | Run program | Run program | Run program | Run program |
| Decision Tree | Run program | Run program | Run program | Run program | Run program | Run program |
| KNN | Run program | Run program | Run program | Run program | Run program | Run program |
| Gaussian Naive Bayes | Run program | Run program | Run program | Run program | Run program | Run program |
| Random Forest | Run program | Run program | Run program | Run program | Run program | Run program |

### Graphs
The program saves:
- `outputs/all_models_metric_comparison.png`
- One comparison graph per metric
- One confusion-matrix graph per model

Include the graphs in the final report.

### Observations on model performance
Write observations only after reviewing the generated metrics and graphs.
Discuss:
- Which model has the highest accuracy?
- Which model has the highest AUC?
- Which model has the best precision and recall?
- Which model has the highest F1 and MCC?
- Whether a model's accuracy is high despite weak minority-class recall.
- Which model is the overall winner and why?

**Overall winner:** Select the model with the highest MCC for this project, then
explain whether AUC and F1 support that choice. The winner must be based on your
actual run, not assumed in advance.

## Preprocessing
1. Remove duplicate rows.
2. Convert `?` values into missing values.
3. Impute numerical missing values using the training-set median.
4. Impute categorical missing values using the training-set most frequent value.
5. One-hot encode categorical features.
6. Standardize numerical features.
7. Split data into 80% training and 20% testing using stratification and seed 42.
8. Fit preprocessing only on the training data through a scikit-learn Pipeline.

## Model configurations
- Logistic Regression: `max_iter=1000`
- Decision Tree: `max_depth=12`
- KNN: `n_neighbors=5`
- Gaussian Naive Bayes: default parameters
- Random Forest: 150 trees and `max_depth=18`

These are baseline configurations. If you tune them, document the changes and
keep the test set separate from model selection.

## Execution instructions
Run from the project root:

```bash
pip install -r requirements.txt
python model/train_models.py
```

The first run needs internet access to download the UCI dataset. The program
creates `test_data.csv`, saves trained model files under `model/`, and saves
metrics and plots under `outputs/`.

## Reproducibility
Random seed: `42`.

## Important submission reminder
The assignment PDF must include the working GitHub repository link, a screenshot
of execution on BITS Virtual Lab, and the completed README content. Replace all
placeholders with your own run results and repository details.
