# Customer Churn Analysis

Logistic regression analysis of customer churn for a telecom provider, using the IBM/Kaggle Telco Customer Churn dataset (7,043 customers, 50 features). Built as a final project for MGSC 410.

## Overview

The goal was to identify which customer attributes and service choices most strongly predict churn, and to build a model that reliably flags at-risk customers.

**Approach:**
- Cleaned and prepared the dataset (missing-value handling for offer/internet-type fields, binary encoding of churn labels, class-imbalance check)
- Exploratory data analysis, including a correlation matrix to surface the numeric features most associated with churn (satisfaction score, tenure, referrals, revenue, charges)
- Built a logistic regression model (`statsmodels`) on one-hot-encoded categorical features, dropping fields that would leak the outcome (e.g. churn score, churn reason) or cause quasi-separation (satisfaction score)
- Converted model coefficients to odds ratios and percent change in odds to make the effect of each feature interpretable
- Evaluated performance with accuracy, precision, recall, F1, confusion matrix, and ROC AUC on a held-out test set

**Key findings:**
- Two-year contracts reduce the odds of churn by ~93% relative to month-to-month; one-year contracts by ~77%
- Premium tech support and streaming movie subscriptions are each associated with roughly a 56% decrease in churn odds
- More dependents and more referrals are both associated with lower churn odds
- Being married and using mailed-check payment are associated with higher churn odds
- The model reached 85.4% accuracy, 75.2% precision, and 67.2% recall on the test set

## Files
- `MGSC_410_Final_Project.ipynb` — full analysis: data prep, EDA, modeling, and evaluation
- `MGSC 410 Final Presentation (2).pdf` — presentation summarizing the approach and findings

## Tech stack
Python · pandas · statsmodels · scikit-learn · seaborn/matplotlib
