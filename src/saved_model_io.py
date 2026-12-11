import json
from pathlib import Path
import joblib


def save_model_artifact(model, model_name: str, feature_names: list[str], metrics: dict | None = None, base_dir: Path | None = None) -> Path:
    """Persist a trained model (.joblib) and its evaluation metadata (.json) to disk."""
    # Default to project root (parent of src/) when called outside a custom base directory
    
    project_root = base_dir if base_dir is not None else Path(__file__).resolve().parent.parent
    save_dir = project_root / "saved_model"
    save_dir.mkdir(parents=True, exist_ok=True)

    # function which balances smaller artifact file size with fast load/save times
    model_path = save_dir / f"{model_name}.joblib"
    joblib.dump(model, model_path, compress=3)

    # Record estimator class, feature list, and metrics alongside the serialized model
    metadata = {
        "model_name": model_name,
        "estimator_type": type(model).__name__,
        "n_features": len(feature_names),
        "feature_names": list(feature_names),
        "metrics": metrics or {},
    }
    meta_path = save_dir / f"{model_name}_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return model_path