# DengAI - Dengue Fever Prediction

Term project for OPIM390 (Business Analytics) based on the [DengAI challenge](https://www.drivendata.org/competitions/44/dengai-predicting-disease-spread/) hosted on DrivenData.

The goal is to predict weekly dengue fever cases in two cities — **San Juan, Puerto Rico** and **Iquitos, Peru** — using environmental and climate data provided by NOAA and the CDC.

**Leaderboard MAE: 23.0144**

## About the Challenge

Dengue fever is a mosquito-borne disease common in tropical regions. Since mosquito populations are heavily influenced by weather, the idea is to use climate variables (temperature, humidity, precipitation, vegetation indices) to forecast outbreak severity on a weekly basis.

The dataset includes ~20 environmental features per week, spanning 1990–2008 for San Juan and 2000–2010 for Iquitos. There are gaps in the data that need to be handled. Predictions are evaluated using Mean Absolute Error (MAE).

More details: https://www.drivendata.org/competitions/44/dengai-predicting-disease-spread/

## Approach

The two cities behave very differently. San Juan has smooth seasonal cycles with gradual build-ups, while Iquitos has erratic, spiky outbreaks driven by short-term weather events. Because of this, I split the data by city and tuned separate models for each.

### Preprocessing

- Linear interpolation for missing weather values (keeps the trend smooth)
- Last Observation Carried Forward for edge cases at the start/end of the series
- Median imputation as a last resort

### Feature Engineering

The key insight was that weather affects dengue cases with a delay — mosquitoes need time to breed after favorable conditions, and then the virus needs an incubation period. So I built lagged and rolling-window features:

| Feature | San Juan | Iquitos |
|---|---|---|
| Humidity rolling window | 12 weeks | 3 weeks |
| Humidity biological lag | 8 weeks | 1 week |

Other features:
- 3-week rolling means for min/max temperature
- 3-week cumulative precipitation
- Temperature x humidity interaction term
- Sin/cos encoding for week-of-year (seasonality)
- NDVI vegetation index (Iquitos only, relevant due to the rainforest environment)

### Model

I tried several approaches — naive linear models (too simple), pure XGBoost (overfits), pure GLM (underfits), and Facebook Prophet (couldn't handle the spikes). The best result came from a hybrid ensemble:

- **70% XGBoost** — captures non-linear patterns and outbreak spikes well
- **30% Negative Binomial GLM** — acts as a regularizer, prevents overfitting

XGBoost is trained on log-transformed case counts (`log1p`) to handle the skewed distribution. City-specific hyperparameters were tuned via grid search (e.g., San Juan uses `eta=0.05, nrounds=180`; Iquitos uses `eta=0.08, nrounds=120`).

A 5-week rolling mean is applied as post-processing to smooth out high-frequency noise in the predictions.

### Validation

Temporal split: data before 2005 for training, after 2005 for validation. This ensures the model only uses past information to predict the future.

## Results

| Metric | MAE |
|---|---|
| San Juan (train) | 15.53 |
| Iquitos (train) | 4.12 |
| Overall (train) | 11.45 |
| **Test (leaderboard)** | **23.01** |

The gap between train and test MAE is expected — the post-2005 period had outbreak dynamics that weren't present in earlier data. The hybrid approach handled this better than pure ML models, which overfit more severely.

## Project Structure

```
.
├── Project.R                    # Full pipeline (preprocessing, training, prediction)
├── OPIM390 Term Project.pdf     # Written report with detailed analysis
└── README.md
```

## How to Run

1. Place the competition data files in a `desktop/DENGAI/` directory:
   - `dengue_features_train.csv`
   - `dengue_labels_train.csv`
   - `dengue_features_test.csv`
2. Open `Project.R` in RStudio
3. Install dependencies if needed:
   ```r
   install.packages(c("dplyr", "zoo", "xgboost", "MASS", "readr", "ggplot2", "gridExtra"))
   ```
4. Run the script — it will generate `submission_final_project.csv` and two plot files

## Built With

R, using `xgboost`, `MASS` (for `glm.nb`), `dplyr`, `zoo`, `ggplot2`
