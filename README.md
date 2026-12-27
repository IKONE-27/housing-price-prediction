# California Housing: Regression Benchmark

Personal machine learning project predicting median house value on the scikit-learn California Housing dataset (20,640 rows, 8 original features, no missing values). The goal is to compare several models, test whether engineered features help, and understand where the models fail.

## Approach

- **Exploration** in `notebooks/01_exploration.ipynb`.
- **Geographic features** (`src/features.py`): approximate distances, in degrees, to Los Angeles, San Francisco, San Diego, San Jose and Sacramento, plus the minimum of these (`DistMinVille`).
- **Neural network preprocessing** (`src/preprocessing.py`): clipping at the 1st-99th percentiles learned on the training set, `log1p` on Population, then standardization.
- **Models**: linear regression, random forest, gradient boosting (default, tuned, with geographic features) and a PyTorch MLP (256-128-64, dropout 0.1).
- **Tracking**: every run is logged with MLflow.
- **Analysis**: error by price range, maps, permutation importance and partial dependence.

## Results (held-out test set)

| Model | R² (clean test) | RMSE (clean) | R² (full test) | RMSE (full) |
|---|---|---|---|---|
| **Gradient boosting + geo features** | **0.8528** | **0.4396** | **0.8522** | **0.4401** |
| Gradient boosting (tuned) | 0.8462 | 0.4494 | 0.8456 | 0.4499 |
| Gradient boosting (default) | 0.8366 | 0.4632 | 0.8360 | 0.4636 |
| MLP (256-128-64, dropout 0.1) | 0.8092 | 0.5005 | 0.8084 | 0.5010 |
| Random forest | 0.8088 | 0.5010 | 0.8084 | 0.5011 |
| Linear regression | 0.6424 | 0.6852 | 0.3904 | 0.8938 |

"Clean test" excludes extreme rows; "full test" keeps them.

## Key findings

- Geographic features gave a modest gain: in 5-fold cross-validation they reached R² 0.8529 (std 0.0055). Ratio features did not help meaningfully.
- The MLP matches the random forest but stays behind gradient boosting on this tabular data.
- Linear regression is the only model that collapses when extreme rows are kept (R² 0.64 to 0.39).
- The target is capped around 5, which limits accuracy on the most expensive areas.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab
```

Then open `notebooks/01_exploration.ipynb` and run all cells.