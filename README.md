# Adult Income Classification – Machine Learning Assignment 2

## a. Problem statement

The objective of this assignment is to build and compare machine learning classification models that predict whether a person's annual income is '<=50K' or '>50K' using census data.

Five classification models were trained and evaluated on the same dataset and test set.

## b. Dataset description

- **Dataset:** Adult/Census Income
- **Source:** UCI Machine Learning Repository
- **Dataset URL:** https://archive.ics.uci.edu/dataset/2/adult
- **Target variable:** 'income'
- **Problem type:** Binary classification
- **Number of input features:** 14
- **Number of records after duplicate removal:** 32,537

The dataset contains 6 numerical features and 8 categorical features. It includes information such as age, education, occupation, working hours, marital status and native country.

**Missing values:** The source dataset uses '?' for missing categorical values. After duplicate removal, missing values were found in:

| Feature | Missing values |
|---|---:|
| workclass | 1836 |
| occupation | 1843 |
| native-country | 582 |

**Class distribution:**

| Income class | Records | Percentage |
|---|---:|---:|
| '<=50K' | 24698 | 75.91% |
| '>50K' | 7839 | 24.09% |

The dataset has more records in the '<=50K' class, so class imbalance was examined and a stratified train-test split was used.

## c. GitHub Repository Link

**GitHub Repository:** https://github.com/2026ct05133/adult_income_classification_assignment.git

## d. Models used and evaluation

The following five classification models were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest (Ensemble)

The models were evaluated using Accuracy, AUC, Precision, Recall, F1-score and Matthews Correlation Coefficient (MCC).

### Model comparison table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8569 | 0.9099 | 0.7437 | 0.6199 | 0.6762 | 0.5893 |
| Decision Tree | 0.8577 | 0.8954 | 0.7399 | 0.6314 | 0.6813 | 0.5936 |
| KNN | 0.8379 | 0.8653 | 0.6778 | 0.6237 | 0.6496 | 0.5452 |
| Gaussian Naive Bayes | 0.5361 | 0.7492 | 0.3369 | 0.9560 | 0.4983 | 0.3300 |
| Random Forest (Ensemble) | 0.8677 | 0.9218 | 0.7963 | 0.6059 | 0.6882 | 0.6153 |

### Graph representation

The project generates the following visualizations:

Figure 1: All Models Metrics Evaluation

![All Models Metrics Evaluation](outputs/all_models_metric_comparison.png)

Figure 2: Model Accuracy Comparison

![Model Accuracy Comparison](outputs/accuracy_comparison.png)

Figure 3: ROC Curve Comparison

![ROC Curve Comparison](outputs/auc_comparison.png)

Figure 4: Precision Comparison

![Precision](outputs/precision_comparison.png)

Figure 5: Recall Comparison

![Recall](outputs/recall_comparison.png)

Figure 6: F1-Score Comparison

![F1-Score Comparison](outputs/f1_comparison.png)

Figure 7: MCC Comparison

![MCC Comparison](outputs/mcc_comparison.png)

### Observations on model performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Achieved 85.69% accuracy and 0.9099 AUC. It provided a good baseline, with 0.7437 precision and 0.6199 recall for the '>50K' class. |
| Decision Tree | Achieved 85.77% accuracy. Its recall and F1-score were slightly higher than Logistic Regression, but its AUC was lower at 0.8954. |
| KNN | Achieved 83.79% accuracy and 0.8653 AUC. Its overall results were lower than those of Logistic Regression, Decision Tree and Random Forest. |
| Gaussian Naive Bayes | Achieved 53.61% accuracy and the lowest MCC (0.3300). It had the highest recall (0.9560) for the '>50K' class, but its precision was low (0.3369). |
| Random Forest (Ensemble) | Achieved the highest accuracy (86.77%), AUC (0.9218), precision (0.7963), F1-score (0.6882) and MCC (0.6153). Its recall was 0.6059. |

**Overall Winner: Random Forest**

Random Forest is the overall winner based on the highest MCC of 0.6153. It also achieved the highest accuracy, AUC, precision and F1-score among the five models. Gaussian Naive Bayes had higher recall, but its low precision and MCC resulted in weaker overall performance.

## Preprocessing

The following preprocessing steps were applied:

1. Removed duplicate records.
2. Converted '?' values into missing values.
3. Imputed numerical missing values using the median.
4. Imputed categorical missing values using the most frequent value.
5. Applied one-hot encoding to categorical features.
6. Standardized numerical features.
7. Split the dataset into 80% training data and 20% test data.
8. Used stratification to maintain class distribution.
9. Used a fixed random seed of '42'.
10. Fitted preprocessing on training data only using a scikit-learn pipeline.

## Model configurations

- **Logistic Regression:** 'max_iter=1000'
- **Decision Tree:** 'max_depth=12'
- **KNN:** 'n_neighbors=5'
- **Gaussian Naive Bayes:** Default parameters
- **Random Forest:** 150 trees, 'max_depth=18'

## Execution instructions

Run these commands from the project root directory:

```bash
pip install -r requirements.txt
python model/train_models.py
```

The first run requires an internet connection to download the dataset from the UCI repository. The program generates 'test_data.csv', saves the trained model files under 'model/', and saves evaluation results and graphs under 'outputs/'.

## Reproducibility

- **Train-test split:** 80:20
- **Random seed:** '42'
- The same test set was used to evaluate all five models.