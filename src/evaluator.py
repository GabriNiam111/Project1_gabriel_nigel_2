import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


class ModelEvaluator:
    """Evaluates trained classification models and selects the best performer.

    Intent:
        Provides a reusable, config-driven evaluation stage for the ML pipeline
        without hardcoding file paths, metric averaging rules, or model names.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initializes evaluator settings from the pipeline configuration.

        Args:
            config: Dictionary loaded from MLPipelineConfig / Config.
        """
        self.output_dir = Path(config.get("saved_model_dir", "saved_model"))
        self.metrics_filename = config.get("metrics_filename", "evaluation_metrics.json")
        self.average_type = config.get("metric_average", "weighted")
        self.primary_metric = config.get("primary_metric", "f1_score")

    def compute_metrics(self, y_true: pd.Series, y_pred: Any, model_name: str) -> Dict[str, Any]:
        """Calculates standard classification metrics for a single model.

        Intent:
            Centralizes metric calculation in one helper method to avoid code
            repetition across multiple trained models.
        """
        return {
            "model_name": model_name,
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(
                float(precision_score(y_true, y_pred, average=self.average_type, zero_division=0)), 4
            ),
            "recall": round(
                float(recall_score(y_true, y_pred, average=self.average_type, zero_division=0)), 4
            ),
            "f1_score": round(
                float(f1_score(y_true, y_pred, average=self.average_type, zero_division=0)), 4
            ),
        }

    def evaluate_single_model(
        self, model: Any, X_test: pd.DataFrame, y_test: pd.Series, model_name: str
    ) -> Dict[str, Any]:
        """Generates predictions and prints a detailed report for one model.

        Intent:
            Separates single-model inference and reporting from batch evaluation.
        """
        predictions = model.predict(X_test)
        metrics = self.compute_metrics(y_test, predictions, model_name)

        print(f"\n=== Classification Report: {model_name} ===")
        print(classification_report(y_test, predictions, zero_division=0))
        return metrics

    def evaluate_all_models(
        self, trained_models: Dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Evaluates all trained models, saves results, and identifies the best model.

        Intent:
            Iterates cleanly over any number of models passed from main.py,
            exports metrics to JSON, and selects the winner based on config.
        """
        results: List[Dict[str, Any]] = []

        for model_name, model in trained_models.items():
            model_metrics = self.evaluate_single_model(model, X_test, y_test, model_name)
            results.append(model_metrics)

        best_model_entry = max(results, key=lambda item: item[self.primary_metric])
        best_model_name = best_model_entry["model_name"]

        self._export_metrics(results, best_model_name)
        return results, best_model_name

    def _export_metrics(self, results: List[Dict[str, Any]], best_model_name: str) -> None:
        """Writes all evaluation scores and the winning model name to disk.

        Intent:
            Ensures experiment results are persisted cleanly for README reporting.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / self.metrics_filename

        payload = {
            "primary_selection_metric": self.primary_metric,
            "best_model": best_model_name,
            "results": results,
        }

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4)

        print(f"\nSaved evaluation summary to {output_path}. Best model: {best_model_name}")
