# Predicting Outpatient Appointment No-Shows and Evaluating Reminder Strategies

**MGS 3001: Python Programming for Business | Wen Zhang**

## Overview

A simulation-based course project using 12,000 synthetic outpatient appointments and eight pre-attendance predictors to compare logistic regression and decision trees, then evaluate how a limited reminder budget can be allocated. No real patient records or observed hospital intervention outcomes are used.

## Predictive Results

![Held-out model performance](no_show_model_results.png)

| Test metric | Logistic regression | Decision tree |
|---|---:|---:|
| ROC-AUC | 0.6785 | 0.6425 |
| No-shows captured in highest-risk 30% | 50.1% | 45.6% |

The logistic model identifies 290 of 579 synthetic test-set no-shows within the 720 highest-risk appointments. An all-attend baseline already achieves 75.875% accuracy, so accuracy alone is not an informative benchmark.

## Data and Methods

- Eight predictors: age, booking lead time, prior missed visits, travel time, income status, chronic-condition status, appointment timing and insurance coverage.
- Stratified split: 7,200 training, 2,400 validation and 2,400 test records.
- Decision-tree depth selected from 3, 5, 7 and 10 on validation ROC-AUC, with minimum leaf size 60. Model family is selected on validation performance.
- Final models are refitted on training plus validation data before test evaluation. Test outcomes are withheld from model selection.

```text
Logistic model: P(no-show | X) = 1 / (1 + exp[-(intercept + beta X)])
Recall at 30% capacity = no-shows in top 720 / all test no-shows
```

## Reminder-Strategy Results

| Outcome | Universal reminders | Targeted reminders |
|---|---:|---:|
| Appointments contacted | 2,400 | 720 |
| Reminder expenditure (US$) | 480 | 144 |
| Expected no-shows averted | 115.8 | 58.0 |
| Cost per expected no-show averted (US$) | **4.15** | **2.48** |

Assumptions: US$0.20 per reminder, full reachability and a homogeneous 20% relative reduction in no-show risk. Expected counts are scenario calculations and can be fractional. Reminder effectiveness is not estimated from the appointment data.

```text
Reminder expenditure = appointments contacted * 0.20
Expected no-shows averted = baseline no-shows in selected group * 0.20
Cost per expected no-show averted = expenditure / expected no-shows averted
```

Targeting lowers reminder expenditure by 70% and unit cost by approximately 40%, while preventing fewer missed appointments overall. This illustrates a resource-allocation trade-off, not unconditional superiority.

## Reproduce the Analysis

```bash
python run_analysis.py
```

Seed: 20261123. Exact runtime versions are recorded in [summary.json](summary.json). The outcome is sampled from a specified logistic data-generating model whose coefficients are visible in [run_analysis.py](run_analysis.py); there is no repeated-patient structure.

| File | Contents |
|---|---|
| [run_analysis.py](run_analysis.py) | Data generation, model comparison and scenarios |
| [synthetic_appointments.csv](synthetic_appointments.csv) | Synthetic appointment records |
| [model_metrics.csv](model_metrics.csv) | Detailed predictive metrics |
| [assumption_based_scenarios.csv](assumption_based_scenarios.csv) | Sensitivity scenarios at 10%, 20% and 30% relative risk reductions |
| [summary.json](summary.json) | Runtime versions and numerical results |

## Interpretation and Limitations

Synthetic associations reflect the data-generating process. Prediction does not establish responsiveness to reminders. The optional US$80 value in the scenario file is illustrative recovered capacity, not demonstrated cash savings. Real deployment requires external validation, causal intervention evidence, subgroup calibration and fairness checks, and local cost assessment.
