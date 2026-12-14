# Software Defect Prediction

## Research Title
Evaluating the Impact of Feature Selection on
Machine Learning-Based Software Defect Prediction

## Author
Sukhdeep Singh

## University
GISMA University of Applied Sciences

## Project Overview
This project investigates the impact of feature
selection on machine learning-based software
defect prediction.

## Datasets
- NASA KC1
- NASA CM1

Dataset source:
https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository

## Machine Learning Models
- Logistic Regression
- Random Forest

## Feature Selection Methods
- SelectKBest
- Recursive Feature Elimination (RFE)

## Experimental Design
- Baseline: 21 features
- Selected features: 5, 10 and 15
- Stratified five-fold cross-validation
- Total experimental configurations: 28

## Installation
pip install -r requirements.txt

## Execution Order
1. python main.py
2. python baseline_models.py
3. python select_kbest.py
4. python rfe_models.py
5. python evaluation.py

## Evaluation Metrics
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision

## Results
The experimental results and performance graphs
are stored in the results folder.


## Conclusion
Feature selection does not consistently improve
prediction performance. Its effectiveness depends
on the dataset, model and selected feature size.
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


## Dataset Setup

The KC1 and CM1 datasets are available from the
NASA PROMISE dataset repository.

Download the datasets using:

```bash
mkdir -p datasets

curl -L https://raw.githubusercontent.com/ApoorvaKrisna/NASA-promise-dataset-repository/main/kc1.csv -o datasets/kc1.csv

curl -L https://raw.githubusercontent.com/ApoorvaKrisna/NASA-promise-dataset-repository/main/cm1.csv -o datasets/cm1.csv
```

Run main.py to generate the cleaned datasets.