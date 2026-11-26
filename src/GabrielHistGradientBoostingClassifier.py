# =====================================================================
# Histogram Gradient Boosting Classifier configuration
# =====================================================================
import json
import os
import sqlite3
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    classification_report, 
    roc_auc_score, 
    confusion_matrix, 
    recall_score,
    f1_score,
    precision_score 
)

from maindatacleaner import (
    CONFIG as CLEANER_CONFIG,
    clean_data,
    engineer_features,
    ingest_data,
    verify_cleaned_data
)

# =====================================================================
# CONFIGURATION & HYPERPARAMETERS (Versatility tweaks can be easily made here)
# =====================================================================
CONFIG = {
    **CLEANER_CONFIG,
    "model_name": "hist_gradient_boosting", 
    "source_type": "csv",  # "csv" or "sqlite"
    "sqlite_db_path": "data/ProjectData/machine_readings.db",
    "sqlite_table": "machine_readings",
    "data_path": "data/ProjectData/proj_machine_readings_cleaned.csv",
    "target_column": "maintenance_required",
    "test_size": 0.2,            # Proportion of data used for testing (e.g., 0.2 = 20%)
    "random_state": 42,           # Ensures reproducibility
    "learning_rate": 0.08,
    "max_iter": 200,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "max_depth": 10,             # Maximum depth of each tree (None for unlimited)
    "class_weight": "balanced",
    "use_feature_engineering": True,
    "save_model_dir": "saved_model_hgb",
    "model_filename": "hgb_model.joblib",
    "output_plot_path": "data/hgb_feature_importances.png",
    "top_n_features": 15,
}

def load_raw_dataset(cfg: dict) -> pd.DataFrame:
    """Load data from CSV or SQLite based on configuration."""
    source_type = cfg.get("source_type", "csv").lower()
    if source_type == "sqlite":
        db_path = cfg["sqlite_db_path"]
        table_name = cfg["sqlite_table"]
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"SQLite database not found at '{db_path}'.")
        with sqlite3.connect(db_path) as conn:
            return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    return ingest_data(cfg["data_path"])

def prepare_features_and_target(df: pd.DataFrame, target_column: str):
    """Split dataframe into numeric/encoded feature matrix X and integer target y."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' missing from dataset.")

    y = df[target_column].astype(int)
    X = df.drop(columns=[target_column]).copy()

    # One-hot encode low-cardinality object/category columns (e.g., failure_type)
    obj_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    if obj_cols:
        X = pd.get_dummies(X, columns=obj_cols, drop_first=False, dtype=int)

    # Keep numeric columns only and sanitize any infinite values
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0.0)
    return X, y

def train_and_evaluate(X: pd.DataFrame, y: pd.Series, cfg: dict):
    """Train HistGradientBoostingClassifier and evaluate test metrics."""
    stratify_y = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.get("test_size", 0.2),
        random_state=cfg.get("random_state", 42),
        stratify=stratify_y,
    )

    model = HistGradientBoostingClassifier(
        learning_rate=cfg.get("learning_rate", 0.08),
        max_iter=cfg.get("max_iter", 200),
        max_leaf_nodes=cfg.get("max_leaf_nodes", 31),
        max_depth=cfg.get("max_depth", 10),
        min_samples_leaf=cfg.get("min_samples_leaf", 20),
        class_weight=cfg.get("class_weight", "balanced"),
        random_state=cfg.get("random_state", 42),
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    roc_auc = None
    if len(model.classes_) == 2 and hasattr(model, "predict_proba"):
        pos_idx = int(np.where(model.classes_ == 1)[0][0]) if 1 in model.classes_ else 1
        y_proba = model.predict_proba(X_test)[:, pos_idx]
        roc_auc = float(roc_auc_score(y_test, y_proba))

    metrics = {
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_count": int(X.shape[1]),
    }

    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    if roc_auc is not None:
        print(f"ROC-AUC:   {roc_auc:.4f}")
    print("\nConfusion Matrix:\n", np.array(metrics["confusion_matrix"]))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=cfg.get("random_state", 42),
        n_jobs=-1,
        scoring="f1",
    )
    importances = np.maximum(perm.importances_mean, 0.0)
    return model, metrics, importances, list(X.columns)

def save_importance_plot(importances: np.ndarray, feature_names: list[str], cfg: dict):
    """Save horizontal bar chart of top features by permutation importance."""
    plot_path = cfg.get("output_plot_path")
    if not plot_path:
        return

    parent_dir = os.path.dirname(plot_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    top_n = min(int(cfg.get("top_n_features", 15)), len(feature_names))
    indices = np.argsort(importances)[::-1][:top_n][::-1]

    plt.figure(figsize=(9, 5))
    plt.barh([feature_names[i] for i in indices], importances[indices])
    plt.xlabel("Permutation Importance (F1 Drop)")
    plt.title("Top HistGradientBoosting Features")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved feature importance plot to '{plot_path}'")

def save_artifacts(
    model: HistGradientBoostingClassifier,
    feature_names: list[str],
    importances: np.ndarray,
    metrics: dict,
    cfg: dict,
):
    """Persist trained model and metadata JSON."""
    save_dir = cfg.get("save_model_dir", "saved_model")
    os.makedirs(save_dir, exist_ok=True)

    model_path = os.path.join(save_dir, cfg.get("model_filename", "hgb_model.joblib"))
    joblib.dump(model, model_path)

    ranked_features = [
        {"feature": feature_names[i], "importance": float(importances[i])}
        for i in np.argsort(importances)[::-1]
    ]
    metadata = {
        "model_name": cfg.get("model_name", "hist_gradient_boosting"),
        "target_column": cfg["target_column"],
        "feature_names": feature_names,
        "hyperparameters": {
            "learning_rate": cfg.get("learning_rate"),
            "max_iter": cfg.get("max_iter"),
            "max_leaf_nodes": cfg.get("max_leaf_nodes"),
            "max_depth": cfg.get("max_depth"),
            "min_samples_leaf": cfg.get("min_samples_leaf"),
            "class_weight": cfg.get("class_weight"),
            "random_state": cfg.get("random_state"),
        },
        "metrics": {
            "f1_score": metrics["f1_score"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "roc_auc": metrics["roc_auc"],
            "train_rows": metrics["train_rows"],
            "test_rows": metrics["test_rows"],
            "feature_count": metrics["feature_count"],
        },
        "top_features": ranked_features[:15],
    }
    meta_path = os.path.join(save_dir, "hgb_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model to '{model_path}' and metadata to '{meta_path}'")

if __name__ == "__main__":
    raw_df = load_raw_dataset(CONFIG)
    cleaned_df = clean_data(raw_df, CONFIG["target_column"], config=CONFIG)
    verify_cleaned_data(cleaned_df, CONFIG["target_column"])

    featured_df = engineer_features(
        cleaned_df,
        enabled=CONFIG.get("use_feature_engineering", True),
        fe_config=CONFIG.get("feature_engineering"),
        group_col=CONFIG.get("group_column", "machine_id"),
    )

    X, y = prepare_features_and_target(featured_df, CONFIG["target_column"])
    model, metrics, importances, feature_names = train_and_evaluate(X, y, CONFIG)
    save_importance_plot(importances, feature_names, CONFIG)
    save_artifacts(model, feature_names, importances, metrics, CONFIG)