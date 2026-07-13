# Reproducible Patient Risk Intake Workflow

This project builds a reproducible Python workflow for validating and summarizing public clinical heart failure records. It loads the UCI Heart Failure Clinical Records dataset, validates required fields, cleans records, computes descriptive patient-risk summaries, creates visualizations, and exports clean report files.This project is educational only. It does not diagnose patients, predict individual outcomes, recommend treatment, or replace clinical judgment.

## What I Built

- A reusable Python module: `health_risk_intake.py`
- An executed notebook with saved outputs: `data_workflow.ipynb`
- Cleaned clinical data: `data/cleaned/cleaned_heart_failure_records.csv`
- Grouped feature summary: `reports/clinical_feature_summary.csv`
- Text summary report: `reports/patient_risk_intake_summary.txt`
- Written cited report: `module_summary.pdf`

## Dataset

Dataset: Heart Failure Clinical Records  
Source: https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records  
Dataset size: 299 records and 13 original clinical variables  
Dataset DOI: https://doi.org/10.24432/C5Z89R

The raw CSV is stored at:

```bash
data/raw/heart_failure_clinical_records_dataset.csv
```

## How to Run

From the repository root, move into the project folder:

```bash
cd ai-programming-foundations-project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook data_workflow.ipynb
```

Run the notebook from top to bottom.

## Generated Outputs

Running the notebook regenerates:

- `data/cleaned/cleaned_heart_failure_records.csv`
- `reports/clinical_feature_summary.csv`
- `reports/patient_risk_intake_summary.txt`

The notebook also includes saved outputs and visualizations so reviewers can inspect the workflow without rerunning it first.

## Reproducibility

The workflow separates raw data, cleaned data, source code, notebook analysis, and report outputs. It uses reusable functions with docstrings and stable local file paths so the analysis can be rerun from the first notebook cell.

To regenerate the dependency file after setting up a clean environment, run:

```bash
pip freeze > requirements.txt
```

For this submission, `requirements.txt` intentionally lists the top-level packages needed to run the workflow instead of every transitive dependency from the local environment.

## Responsible Practice Reflections

Poor data cleaning could introduce clinical bias if records were dropped inconsistently, missing values were filled without justification, or binary clinical fields were misinterpreted. This project validates required columns, checks missingness and duplicates, preserves the raw dataset, and clearly labels descriptive categories.

Future machine learning work would require train/test splitting, leakage checks, calibration, fairness review, privacy safeguards, and clinical oversight. Neural network preparation would require scaling numeric fields and carefully encoding binary indicators. Agentic automation could help validate files and regenerate reports, but it should not make clinical decisions.
