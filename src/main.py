import argparse
import os
from pathlib import Path
import yaml

from data_loader import DataLoader
from preprocessor import Preprocessor
from model_trainer import ModelTrainer
from evaluator import ModelEvaluator

SRC_DIR = Path(__file__).resolve().parent


class MLPipeline:
    """Orchestrates the end-to-end Machine Learning pipeline."""

    def __init__(self, config_path: str):
        """Loads configuration settings from a YAML file."""
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute() and not cfg_file.exists():
            cfg_file = SRC_DIR / cfg_file.name

        with open(cfg_file, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        # Fix relative csv_path so it works whether run from root or src/
        raw_csv = Path(self.config["data"]["csv_path"])
        if not raw_csv.is_absolute() and not raw_csv.exists():
            self.config["data"]["csv_path"] = str((SRC_DIR / raw_csv).resolve())

    def run(self):
        """Executes data ingestion, preprocessing, model training, and evaluation."""
        print("=== Starting Machine Learning Pipeline ===")

        # Step 1: Data Ingestion (via SQLite)
        print("[1/4] Ingesting data from SQLite...")
        loader = DataLoader(self.config["data"])
        raw_df = loader.load_data()

        # Step 2: Data Cleaning & Feature Engineering
        print("[2/4] Cleaning data and engineering features...")
        processor = Preprocessor(self.config["preprocessing"])
        clean_df = processor.transform(raw_df)
        X_train, X_test, y_train, y_test = processor.split_data(clean_df)

        # Step 3: Model Training & Hyperparameter Tuning (at least 3 models)
        print("[3/4] Training and tuning models...")
        trainer = ModelTrainer(self.config["models"])
        trained_models = trainer.train_and_tune(X_train, y_train)

        # Step 4: Model Evaluation (using ModelEvaluator) & Saving Best Model
        print("[4/4] Evaluating models and saving the best performer...")
        clean_estimators = {
            name: trainer._unpack_result(raw)[0]
            for name, raw in trained_models.items()
        }
        evaluator = ModelEvaluator(self.config.get("output", {}))
        results, best_model_name = evaluator.evaluate_all_models(
            clean_estimators, X_test, y_test
        )

        best_model = trainer.evaluate(trained_models, X_test, y_test)
        os.makedirs("saved_model", exist_ok=True)
        trainer.save_model(best_model, self.config["output"]["model_path"])

        print(f"=== Pipeline Completed Successfully (Best: {best_model_name}) ===")


def parse_args():
    """Allows passing a custom config file path via command line."""
    parser = argparse.ArgumentParser(description="Run the EGT309 ML Pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(SRC_DIR / "MLPipelineConfig"),
        help="Path to the configuration YAML file."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pipeline = MLPipeline(config_path=args.config)
    pipeline.run()
