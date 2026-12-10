# Group Members section:
# Group Name: Fast Forward
# Project: 'Gabriel & Nigel's Machine Predictive Maintenanace Pipeline'
# Members: Gabriel Niam, Nigel Sim

# File Ownership/ Contribution
# Gabriel Niam:
# `src/maindatacleaner.py` — Data ingestion, cleaning, validation, and feature engineering
# `src/GabrielRandomForest.py` — Random Forest training, evaluation, feature importance plotting, and `saved_model/` artifact export
# `src/GabrielHistGradientBoostingClassifier.py` — Histogram Gradient Boosting training, evaluation, permutation importance, and `saved_model/` artifact export
# `src/GabrielLogisticRegression.py` — `StandardScaler` + `LogisticRegression` pipeline training, evaluation, and `saved_model/` artifact export
# src/saved_model_io.py - the docker pipeline code

# Additional coding files(gabriel):
# `src/data_loader.py`, `src/preprocessor.py`, `src/model_trainer.py`, and `src/MLPipelineConfig` — YAML-driven pipeline adapters and configuration

# Nigel Sim:
# 'eda.ipynb' - Exploratory data analysis of sensor readings, missing values, distributions, and target class balance
# `src/main.py` - end-to-end ML pipeline orchestration code driven by YAML configuration
# `src/evaluator.py` - Class-based model evaluation module computing classification metrics and selecting the best performer


# How to run run.sh pipeline
# 1. Install dependencies from `Requirements.txt`:
#   powershell
#   pip install -r Requirements.txt 
# bash run.sh          # Runs full pipeline (default: all)
# bash run.sh clean    # Data cleaning and feature engineering only
# bash run.sh rf       # Random Forest model only
# bash run.sh hgb      # HistGradientBoosting model only
# bash run.sh logreg   # Logistic Regression pipeline only

# example of a successful pipeline run
# [1/4] Running data cleaning and feature engineering...
# Raw shape: (100000, 13)
# Cleaned shape: (100000, 12)
# Featured shape: (100000, 17)
# Remaining nulls: 0
# Verification passed, Report is ready for viewing. {'rows': 100000, 'columns': 12, 'remaining_nulls': 0, 'duplicate_rows': 0, 'duplicate_column_names': False, 'out_of_bounds': {}, 'target_clean_int': True}
# Saved cleaned dataset to 'data/ProjectData/proj_machine_readings_cleaned.csv' ((100000, 17))

# [2/4] Running Random Forest model...
# F1-Score:  1.0000
# Precision: 1.0000
# Recall:    1.0000
# ROC-AUC:   1.0000

# Saved feature importance plot to 'data/feature_importances.png'
# Saved model to 'saved_model\random_forest_model.joblib' and metadata to 'saved_model\RandomForest_metadata.json'

# [3/4] Running HistGradientBoosting model...
# F1-Score:  1.0000
# Precision: 1.0000
# Recall:    1.0000
# ROC-AUC:   1.0000

# Saved feature importance plot to 'data/hgb_feature_importances.png'
# Saved model to 'saved_model\hgb_model.joblib' and metadata to 'saved_model\hgb_metadata.json'

# [4/4] Running Logistic Regression model...
# F1-Score:  0.9581
# Precision: 1.0000
# Recall:    0.9195
# ROC-AUC:   0.9905

# Saved feature importance plot to 'data/LogReg_feature_importances.png'
# Saved model to 'saved_model\LogReg_model.joblib' and metadata to 'saved_model\LogReg_metadata.json'
# Pipeline finished successfully (mode: all).

# EDA Summary:
# temperature has 14.0% missing values (14,000 rows) and vibration has 6.7% negative values (6,703 rows, down to -106.98) that pull its mean (43.32) below its median (48.64), which need to be cleaned, even tho the dataset has zero duplicates
# humidity (30.0–80.0), pressure (1.0–5.0), and energy_consumption (0.50–5.00), have no nulls or obvious out-of-range values, alongside operational/risk columns (machine_status, anomaly_flag, predicted_remaining_life, failure_type, downtime_risk).
# maintenance_required = 1 is ~19.7% (80.3% is 0) — roughly a 4:1 skew — so accuracy alone won't tell the full story and class-imbalance handling is warranted.

# Docker Development Environment Instructions:
# The pipeline can be run directly with Python on your host machine or inside a `python:3.13-slim` container for a consistent runtime environment:

# * **Build the image (from the project root):**
#   ```powershell
#   docker build -t predictive-maintenance-pipeline . ```

# run the full sequence of the pipeline in one container:
# docker run --rm -v "${PWD}:/app" predictive-maintenance-pipeline bash run.sh

# run specific pipeline stages in the container
# docker run --rm -v "${PWD}:/app" predictive-maintenance-pipeline bash run.sh rf

# Open interactive bash shell for container development
# docker run --rm -it -v "${PWD}:/app" predictive-maintenance-pipeline bash

# ML Pipeline(main.py)
# End-to-end ML pipeline (MLPipeline) which loads a YAML configuration file and runs SQLite data ingestion (DataLoader), cleaning/feature engineering (Preprocessor), model training/tuning (ModelTrainer), evaluation, and model serialization.

# Justification of Engineered features in python files
# During preprocessing in `src/maindatacleaner.py`, the dataset expands from **12 cleaned columns to 17 engineered features** across 100,000 rows and 50 machines (`group_col="machine_id"`):
# * **Per-Machine Contextual & Rolling Aggregations:** Grouping readings by `machine_id` anchors each sensor observation against that specific machine's baseline behavior and recent operating trajectory. Because 50 distinct machines can operate under different normal load profiles, relative deviations and rolling trends help separate normal unit-level variance from genuine mechanical degradation.
# * **Domain & Sensor Interaction Features:** Combining related physical readings captures compounded stress states (such as simultaneous thermal and mechanical load spikes) that single raw sensor columns miss in isolation.
# * **String Cleanup & Data Normalisation:** this portion comes from maindatacleaner.py & it Converts and sorts timestamps (`timestamp`) when present (dropping them unless `keep_timestamp` is enabled), normalizes `failure_type` text values (mapping blanks/null-like strings to `"Unknown"`), clips or takes absolute values on configured numeric columns (`abs_columns`, `bounds`), imputes missing values, and drops non-numeric columns (`timestamp`, `failure_type`) before model fitting.

# Why I picked Random Forest model, HistGradientBoosting model & Logistic Regression model and why some parts of the models were tuned
# 1. **Random Forest (`RandomForestClassifier`):** Selected as an ensemble bagging baseline capable of capturing non-linear sensor thresholds and multi-feature interactions without requiring feature scaling (`n_estimators=150`, `max_depth=12`).
# 2. **Histogram Gradient Boosting (`HistGradientBoostingClassifier`):** Selected for high predictive accuracy and fast training on 100,000 tabular rows via histogram-based tree splitting (`learning_rate=0.08`, `max_iter=200`, `max_leaf_nodes=31`, `max_depth=10`, `min_samples_leaf=20`).
# 3. **Logistic Regression (`Pipeline` with `StandardScaler` + `LogisticRegression`):** Selected as a fast, interpretable linear benchmark; wrapping `StandardScaler` inside a `Pipeline` prevents data leakage across the train/test split and puts all engineered features on a uniform scale prior to regularization.

# Hyperparameter & Class-Imbalance Tuning:
# * **Class Weighting (`class_weight="balanced"`):** Applied across models to counter the ~80/20 class distribution (`16,061` non-maintenance vs. `3,939` maintenance cases in the test set), penalizing missed maintenance events more heavily so the minority positive class is not overshadowed.
# * **Tree Regularization (`max_depth`, `min_samples_leaf`, `max_leaf_nodes`):** Constrains tree growth and leaf support to prevent overfitting on noisy sensor fluctuations while keeping inference lightweight.

# ## Evaluation Metrics & Problem Alignment
# In predictive maintenance, false negatives (missing an impending failure) risk unplanned equipment downtime and costly damage, whereas false positives (unnecessary maintenance alerts) consume technician hours and spare parts. Because the dataset is imbalanced (~19.7% positive maintenance cases), raw accuracy alone can be misleading:
# * **Recall (Sensitivity):** Measures the proportion of actual `maintenance_required = 1` cases successfully caught—our primary safeguard against missed failures and unplanned downtime.
# * **Precision:** Measures the proportion of predicted maintenance alerts that truly require intervention, keeping false-alarm dispatch overhead manageable.
# * **F1-Score:** Combines precision and recall into a single harmonic mean, serving as the primary model-comparison metric under class imbalance.
# * **ROC-AUC:** Evaluates class separation across all probability thresholds independently of a fixed `0.5` cutoff, supporting threshold tuning based on maintenance team capacity.
