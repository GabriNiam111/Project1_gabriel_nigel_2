from pathlib import Path
import GabrielRandomForest as rf_mod
import GabrielLogisticRegression as lr_mod
import GabrielHistGradientBoostingClassifier as hgb_mod
from saved_model_io import save_model_artifact


class ModelTrainer:
    """Pipeline adapter that trains the three model scripts, selects the top scorer, and saves artifacts."""
    def __init__(self, cfg: dict):
        # Store per-model hyperparameters from MLPipelineConfig and initialize tracking state
        self.cfg = cfg or {}
        self.results = {}
        self.feature_names = []

    @staticmethod
    def _unpack_result(raw):
        """varying return formats (tuple, dict, or bare estimator) normalized into (estimator, metrics)."""
        # Handles (estimator, metrics) tuples, dicts, or bare estimators
        if isinstance(raw, tuple):
            estimator = raw[0]
            metrics = raw[1] if len(raw) > 1 and isinstance(raw[1], dict) else {}
            return estimator, metrics
        if isinstance(raw, dict):
            return raw.get("model") or raw.get("estimator"), raw.get("metrics", {})
        return raw, {}

    def train_and_tune(self, X_train, y_train):
        """Random Forest, Logistic Regression, and HistGradientBoosting trained using YAML model configs."""
        # Record input feature names so metadata JSONs stay aligned with the trained estimators
        if hasattr(X_train, "columns"):
            self.feature_names = list(X_train.columns)

        self.results = {
            "random_forest": rf_mod.train_and_evaluate(
                X_train, y_train, self.cfg.get("random_forest", {})
            ),
            "logistic_regression": lr_mod.train_and_evaluate(
                X_train, y_train, self.cfg.get("logistic_regression", {})
            ),
            "hist_gradient_boosting": hgb_mod.train_and_evaluate(
                X_train, y_train, self.cfg.get("hist_gradient_boosting", {})
            ),
        }
        return self.results

    def evaluate(self, trained_models, X_test, y_test):
        """Compare trained models by primary metrics, then return the winning model entry."""
        best_entry = None
        best_score = float("-inf")

        for name, raw in trained_models.items():
            estimator, metrics = self._unpack_result(raw)
            # Prioritize F1-score for imbalanced failure detection, falling back to ROC-AUC or accuracy
            score = None
            for key in ("f1", "f1_score", "roc_auc", "accuracy"):
                if isinstance(metrics, dict) and key in metrics and metrics[key] is not None:
                    score = float(metrics[key])
                    break
            if best_entry is None or (score is not None and score > best_score):
                if score is not None:
                    best_score = score
                best_entry = {
                    "name": name,
                    "estimator": estimator,
                    "metrics": metrics or {},
                }

        return best_entry

    def save_model(self, best_model, model_path: str):
        """serialized model (.joblib) and metadata (.json) delegated to saved_model_io by exporting serialized model"""
        target_path = Path(model_path)
        save_model_artifact(
            best_model["estimator"],
            best_model["name"],
            feature_names=self.feature_names,
            metrics=best_model.get("metrics", {}),
            base_dir=target_path.parent,
        )