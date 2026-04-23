# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Kaggle competition: binary classification to predict customer churn (probability). Target metric is ROC-AUC. Submissions go to `Data/submission_N.csv`.

## Running the Script

```bash
python customer_churn_prediction.py
```

The script expects data at `./Data/train.csv` and `./Data/test.csv`.

## Key Dependencies

```bash
pip install pandas numpy matplotlib torch scikit-learn xgboost
```

## Architecture

`customer_churn_prediction.py` is a single script exported from Google Colab. It contains two sequential modeling approaches:

**Approach 1 — PyTorch MLP** (lines 10–179): `ChurnDataset` wraps train/test splits into PyTorch `Dataset`s. `ChurnPred` is a 3-layer MLP (input → 32 → 16 → 1). `BCEWithLogitsLoss` with `pos_weight` handles class imbalance. `fit()` trains with Adam; `evaluate()` computes batch-averaged loss and accuracy.

**Approach 2 — XGBoost** (lines 183–263, the active submission path): reads data fresh, engineers two extra features (`AvgCharge = TotalCharges / (tenure+1)`, `NumServices` count), concatenates train+test before `get_dummies` so column alignment is guaranteed, then scales numeric columns. `XGBClassifier` with `early_stopping_rounds=10` on a validation split. Final output is `predict_proba[:, 1]` (churn probability).

## Data & Feature Notes

- Target: `Churn` column — mapped `Yes→1`, `No→0`
- Binary columns converted with `.replace({"Yes":1,"No":0})`: `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`
- `gender`: `Female→1`, `Male→0`
- Remaining categoricals one-hot encoded via `pd.get_dummies(drop_first=True)` on the combined train+test frame
- Scaled features: `tenure`, `MonthlyCharges`, `TotalCharges`, `AvgCharge` (StandardScaler fit on train only)

## Submission Workflow

Increment the submission filename before each Kaggle upload:

```python
submission.to_csv("Data/submission_N.csv", index=False)
```

Current highest submission: `submission_8.csv`.
