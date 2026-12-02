# rsm8413-group-assignment-3
# Shared Setup
## Run
Put `Person1_Setup_EDA.ipynb`, `Scope3Training.csv` and `Scope3Test.csv` in one folder, then **Kernel → Restart & Run All**.
Saves: `hist.png`, `scatter.png`, `countries.png`, `industries.png`.

## Variables for the team
| Variable | Value |
|---|---|
| `target` | `"log_Scope3"` |
| `num_cols` | `log_Revenue, log_Scope1, log_Scope2, Year` |
| `cat_cols` | `Country_grp, Industry` |
| `X`, `y` | features and target from `train` |
| `folds` | 5 GroupKFold splits by CompanyID (seed 42) |

```python
cross_val_score(model, X, y, cv=folds, scoring="neg_mean_absolute_error")
```
Metric: MAE of log10(Scope 3). For final predictions use `10 ** model.predict(...)`.

## Decisions
- **log10** of Revenue and Scope 1–3: very skewed data (skewness 7–8 → about 0).
- **OperatingIncome dropped:** 4% missing, r = 0.79 with Revenue.
- **Countries with < 20 rows → "Other"** (learned from train only; covers the 3 test-only countries).
- **GroupKFold:** all years of a company stay in one fold, because test companies are all new.

## Key findings
- Scope 3 vs Revenue r = 0.72; vs Scope 1 r = 0.73 (log scale).
- US, Japan and UK = 44% of companies; 15 countries have < 5 companies.
- 57 industries; median Scope 3 differs about 1,000× between industries.
