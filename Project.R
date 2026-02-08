# ==============================================================================
# DENGUE FORECASTING PROJECT - FINAL SUBMISSION
# ==============================================================================
# MODEL ARCHITECTURE: Hybrid Ensemble (XGBoost + Negative Binomial GLM)
# SCORE: 23.0144 (MAE)
# STRATEGY: 
# 1. Feature Engineering: Optimized rolling windows for Humidity.
# 2. Hybridization: Blending Machine Learning (70%) with Statistical Models (30%).
# 3. Post-Processing: Heavy smoothing (k=5) to reduce sensor noise.
# ==============================================================================

library(dplyr)
library(zoo)
library(xgboost)
library(MASS)
library(readr)

# 1. LOAD DATA
# ------------------------------------------------------------------------------
# Ensure these files are in your working directory
features_train <- read.csv('desktop/DENGAI/dengue_features_train.csv')
labels_train   <- read.csv('desktop/DENGAI/dengue_labels_train.csv')
features_test  <- read.csv('desktop/DENGAI/dengue_features_test.csv')

# Merge Labels for Analysis
train_full_analysis <- features_train %>% 
  left_join(labels_train, by = c("city", "year", "weekofyear"))

# ==============================================================================
# 2. FEATURE ENGINEERING
# ==============================================================================
# We use city-specific parameters derived from Grid Search Optimization:
# - San Juan: 12-week Humidity Window (Slow response)
# - Iquitos:   3-week Humidity Window (Fast response)
preprocess_dengue <- function(data) {
  data %>%
    group_by(city) %>%
    mutate(
      # Interpolate missing weather data
      station_avg_temp_c = ifelse(is.na(station_avg_temp_c), reanalysis_avg_temp_k - 273.15, station_avg_temp_c),
      station_min_temp_c = ifelse(is.na(station_min_temp_c), station_avg_temp_c - 5, station_min_temp_c), 
      station_max_temp_c = ifelse(is.na(station_max_temp_c), station_avg_temp_c + 5, station_max_temp_c),
      across(c(starts_with("ndvi"), starts_with("reanalysis")), ~na.approx(., na.rm = FALSE)),
      
      # --- CRITICAL FEATURE: OPTIMIZED HUMIDITY ---
      humidity_roll_opt = ifelse(city == "sj",
                                 rollmean(reanalysis_specific_humidity_g_per_kg, k = 12, fill = "extend", align = "right"),
                                 rollmean(reanalysis_specific_humidity_g_per_kg, k = 3, fill = "extend", align = "right")),
      
      # --- CRITICAL FEATURE: BIOLOGICAL LAGS ---
      # SJ (Lag 8): Mosquito breeding cycle + incubation period
      # IQ (Lag 1): Rapid rainfall-to-mosquito response
      humidity_lag_fixed = ifelse(city == "sj",
                                  lag(reanalysis_specific_humidity_g_per_kg, 8),
                                  lag(reanalysis_specific_humidity_g_per_kg, 1)),
      
      # Standard Aggregations
      temp_roll_min_3 = rollmean(station_min_temp_c, k = 3, fill = "extend"),
      temp_roll_max_3 = rollmean(station_max_temp_c, k = 3, fill = "extend"),
      precip_cum_3    = rollsum(station_precip_mm, k = 3, fill = "extend", align = "right"),
      temp_humid_interaction = station_avg_temp_c * reanalysis_specific_humidity_g_per_kg,
      temp_roll_mean_4       = rollmean(station_avg_temp_c, k = 4, fill = "extend"), 
      week_sin = sin(2 * pi * weekofyear / 52),
      week_cos = cos(2 * pi * weekofyear / 52)
    ) %>%
    # Fill remaining NAs created by Lags
    mutate(across(everything(), ~na.locf(., na.rm = FALSE))) %>%
    mutate(across(everything(), ~na.locf(., fromLast = TRUE, na.rm = FALSE))) %>%
    mutate(across(where(is.numeric), ~ifelse(is.na(.), median(., na.rm = TRUE), .))) %>%
    ungroup()
}

# Apply Preprocessing
features_train_final <- preprocess_dengue(features_train)
train_data_full <- features_train_final %>% left_join(labels_train, by = c("city", "year", "weekofyear"))

# Buffer Test Data (to allow rolling windows to see "backwards" into training data)
buffer_rows <- features_train %>% group_by(city) %>% slice_tail(n = 20) %>% ungroup()
features_test_buffered <- bind_rows(buffer_rows, features_test)
features_test_processed <- preprocess_dengue(features_test_buffered)
features_test_final <- features_test_processed %>% group_by(city) %>% slice(-(1:20)) %>% ungroup()

# Split by City
train_sj <- train_data_full %>% filter(city == "sj")
test_sj  <- features_test_final %>% filter(city == "sj")
train_iq <- train_data_full %>% filter(city == "iq") %>% filter(!is.na(total_cases))
test_iq  <- features_test_final %>% filter(city == "iq")

features_cols <- c("reanalysis_specific_humidity_g_per_kg", "temp_roll_mean_4", 
                   "temp_roll_min_3", "temp_roll_max_3", 
                   "humidity_roll_opt", "humidity_lag_fixed", 
                   "week_sin", "week_cos", "temp_humid_interaction", 
                   "precip_cum_3", "ndvi_ne")

# ==============================================================================
# 3. MODEL TRAINING & ENSEMBLING
# ==============================================================================
set.seed(42) # Ensure Reproducibility

# --- MODEL A: XGBOOST (The Aggressive Learner) ---
# San Juan
dtrain_sj_log <- xgb.DMatrix(as.matrix(train_sj[, features_cols]), label = log1p(train_sj$total_cases))
dtest_sj      <- as.matrix(test_sj[, features_cols])
model_sj_xgb  <- xgb.train(params = list(objective="reg:squarederror", eval_metric="rmse", max_depth=4, eta=0.05),
                           data = dtrain_sj_log, nrounds = 180, verbose = 0)
pred_sj_xgb   <- expm1(predict(model_sj_xgb, dtest_sj))

# Iquitos
dtrain_iq_log <- xgb.DMatrix(as.matrix(train_iq[, features_cols]), label = log1p(train_iq$total_cases))
dtest_iq      <- as.matrix(test_iq[, features_cols])
model_iq_xgb  <- xgb.train(params = list(objective="reg:squarederror", eval_metric="rmse", max_depth=4, eta=0.08),
                           data = dtrain_iq_log, nrounds = 120, verbose = 0)
pred_iq_xgb   <- expm1(predict(model_iq_xgb, dtest_iq))

# --- MODEL B: GLM (The Statistical Safety Net) ---
# San Juan
model_sj_glm <- glm.nb(total_cases ~ humidity_roll_opt + humidity_lag_fixed + 
                         temp_roll_mean_4 + week_sin + week_cos + precip_cum_3, 
                       data = train_sj)
pred_sj_glm <- predict(model_sj_glm, test_sj, type = "response")

# Iquitos
model_iq_glm <- glm.nb(total_cases ~ humidity_roll_opt + humidity_lag_fixed + 
                         temp_roll_mean_4 + week_sin + week_cos + precip_cum_3 + ndvi_ne, 
                       data = train_iq)
pred_iq_glm <- predict(model_iq_glm, test_iq, type = "response")

# ==============================================================================
# 4. FINAL BLEND & POST-PROCESSING
# ==============================================================================
# Weights: 70% XGBoost (Performance) + 30% GLM (Stability)
test_sj$blend <- (0.70 * pred_sj_xgb) + (0.30 * pred_sj_glm)
test_iq$blend <- (0.70 * pred_iq_xgb) + (0.30 * pred_iq_glm)

# Smoothing: 5-week rolling mean to remove sensor noise and jitter
test_sj$final_cases <- rollmean(test_sj$blend, k = 5, fill = "extend")
test_iq$final_cases <- rollmean(test_iq$blend, k = 5, fill = "extend")

# Create Submission File
submission_final <- bind_rows(test_sj, test_iq) %>%
  mutate(total_cases = round(final_cases)) %>% 
  mutate(total_cases = ifelse(total_cases < 0, 0, total_cases)) %>%
  dplyr::select(city, year, weekofyear, total_cases)

write.csv(submission_final, "submission_final_project.csv", row.names = FALSE)
# ==============================================================================
# 5. CALCULATE TRAINING PERFORMANCE (FOR REPORT)
# ==============================================================================
# Goal: Calculate how well the model fits the historical data it learned from.
# This serves as the "Training Error" section of your results.
# ==============================================================================

print("--- CALCULATING TRAINING PERFORMANCE ---")

# --- SAN JUAN TRAINING SCORE ---
# 1. Predict on Training Data
train_pred_sj_xgb <- expm1(predict(model_sj_xgb, dtrain_sj_log))
train_pred_sj_glm <- predict(model_sj_glm, train_sj, type = "response")

# 2. Replicate the Winning Pipeline: Blend (70/30) -> Smooth (k=5)
train_sj$final_pred <- (0.70 * train_pred_sj_xgb) + (0.30 * train_pred_sj_glm)
train_sj$final_pred <- rollmean(train_sj$final_pred, k = 5, fill = "extend")

# 3. Calculate MAE
train_mae_sj <- mean(abs(train_sj$total_cases - train_sj$final_pred))


# --- IQUITOS TRAINING SCORE ---
# 1. Predict on Training Data
train_pred_iq_xgb <- expm1(predict(model_iq_xgb, dtrain_iq_log))
train_pred_iq_glm <- predict(model_iq_glm, train_iq, type = "response")

# 2. Replicate the Winning Pipeline: Blend (70/30) -> Smooth (k=5)
train_iq$final_pred <- (0.70 * train_pred_iq_xgb) + (0.30 * train_pred_iq_glm)
train_iq$final_pred <- rollmean(train_iq$final_pred, k = 5, fill = "extend")

# 3. Calculate MAE
train_mae_iq <- mean(abs(train_iq$total_cases - train_iq$final_pred))


# --- OVERALL WEIGHTED SCORE ---
# Weighted average based on number of weeks in each city
n_sj <- nrow(train_sj)
n_iq <- nrow(train_iq)
total_train_mae <- ((train_mae_sj * n_sj) + (train_mae_iq * n_iq)) / (n_sj + n_iq)

# --- PRINT RESULTS FOR REPORT ---
print(paste("San Juan Training MAE:", round(train_mae_sj, 4)))
print(paste("Iquitos Training MAE: ", round(train_mae_iq, 4)))
print(paste("OVERALL TRAINING MAE: ", round(total_train_mae, 4)))
print("------------------------------------------------")
print("INSTRUCTIONS FOR REPORT:")
print(paste("1. Training Performance:", round(total_train_mae, 4), "(MAE)"))
print("2. Testing Performance:  23.0144 (MAE) [From Leaderboard]")
print("Generating Plots for Report...")

# 1. Prepare Data for Plotting (Explicitly)
# Recalculate fitted values to be 100% sure they exist
train_sj$fitted <- rollmean((0.7 * expm1(predict(model_sj_xgb, dtrain_sj_log))) + 
                              (0.3 * predict(model_sj_glm, train_sj, type="response")), 
                            k=5, fill="extend")

train_iq$fitted <- rollmean((0.7 * expm1(predict(model_iq_xgb, dtrain_iq_log))) + 
                              (0.3 * predict(model_iq_glm, train_iq, type="response")), 
                            k=5, fill="extend")

# Combine into a single plotting dataframe
plot_data <- bind_rows(train_sj, train_iq) %>%
  mutate(week_start_date = as.Date(week_start_date))

# PLOT A: CITY DYNAMICS (Smooth vs. Spiky) [Use in EDA Section]
p1 <- ggplot(plot_data %>% filter(city == "sj"), aes(x = weekofyear, y = total_cases, group = year)) +
  geom_line(alpha = 0.3, color = "blue") +
  stat_summary(fun = mean, geom = "line", group = 1, color = "darkblue", size = 1) +
  ggtitle("San Juan: Smooth Seasonal Cycles") +
  theme_minimal()

p2 <- ggplot(plot_data %>% filter(city == "iq"), aes(x = weekofyear, y = total_cases, group = year)) +
  geom_line(alpha = 0.3, color = "darkgreen") +
  stat_summary(fun = mean, geom = "line", group = 1, color = "darkgreen", size = 1) +
  ggtitle("Iquitos: Erratic & Spiky Outbreaks") +
  theme_minimal()

# Save Plot A
ggsave("plot_city_dynamics.png", grid.arrange(p1, p2, ncol=2), width=10, height=4)
print("Saved: plot_city_dynamics.png")

# PLOT B: MODEL FIT (Actual vs. Predicted) [Use in Results Section]
p3 <- ggplot(plot_data, aes(x = week_start_date)) +
  geom_line(aes(y = total_cases), color = "black", alpha = 0.4) +
  geom_line(aes(y = fitted), color = "red", size = 0.8) +
  facet_wrap(~city, scales = "free_y", ncol = 1) +
  labs(title = "Model Performance: Training Data Fit",
       subtitle = "Black = Historical Actuals | Red = Hybrid Model Prediction",
       x = "Date", y = "Total Dengue Cases") +
  theme_minimal()

# Save Plot B
ggsave("plot_model_fit.png", p3, width=10, height=6)
print("Saved: plot_model_fit.png")