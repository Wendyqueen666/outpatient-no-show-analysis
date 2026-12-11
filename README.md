# Synthetic appointment no-show analysis

This is a reproducible simulation exercise run by the assistant, not a completed university course assignment or a real hospital study. No real patient data are used. All predictor distributions, outcome-generation coefficients, and intervention assumptions are chosen for demonstration; fitted associations reflect that construction.

Run: python run_analysis.py
Dependencies and exact runtime versions are recorded in summary.json. Seed: 20261123.

Each of 12,000 rows represents a distinct synthetic appointment with no repeated-patient structure. Eight predictors are available before attendance. The no_show outcome is sampled from a specified logistic data-generating model; coefficients are visible in the source. No hospital, investigator, or course affiliation is claimed.

Stratified split: 7,200 training, 2,400 validation, 2,400 test. Tree depth is selected on validation AUC from 3, 5, 7, and 10 with minimum leaf size 60. Model family for the reminder scenario is selected by validation AUC. Final models refit on training plus validation; test outcomes are withheld from model selection. Metrics at threshold 0.5 and at a fixed top-30-percent capacity are both provided. The test cohort contains 579 no-shows. Logistic regression test AUC is 0.6785; the all-attend baseline accuracy is already 75.875%, so accuracy alone is misleading.

For reminders, the selected model ranks test appointments without using their outcomes. The top 720 contain 290 of 579 observed synthetic no-shows. Reminder efficacy is NOT estimated from these data. Scenario assumptions: every selected appointment is reachable, each reminder costs USD 0.20, equal relative risk reductions of 10/20/30 percent across groups, and an illustrative USD 80 value per averted missed appointment. The latter represents notional recovered capacity, not demonstrated cash savings. Scenario counts are expected values and may be fractional. Real effects require causal evaluation; fairness, calibration across patient groups, privacy, and local costs require further assessment.

At an assumed 20% relative reduction: universal reminders cost USD 480 and avert an expected 115.8 no-shows; targeted reminders cost USD 144 and avert an expected 58.0. Targeting has lower intervention cost per expected averted no-show (USD 2.48 versus USD 4.15), but prevents fewer missed appointments overall. It is not unconditionally superior.

Files: source code; synthetic_appointments.csv; model_metrics.csv; assumption_based_scenarios.csv; summary.json.
