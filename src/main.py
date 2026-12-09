import argparse
import os
import yaml

# Import the classes created by you and your teammates
from data_loader import DataLoader
from preprocessor import Preprocessor
from model_trainer import ModelTrainer


class MLPipeline:
    """Orchestrates the end-to-end Machine Learning pipeline."""

    def __init__(self, config_path: str):
        """Loads configuration settings from a YAML file."""
        with open(config_path, "r") as file:
            self.config = yaml.safe_load(file)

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

        # Step 4: Model Evaluation & Saving Best Model
        print("[4/4] Evaluating models and saving the best performer...")
        best_model = trainer.evaluate(trained_models, X_test, y_test)
        
        os.makedirs("saved_model", exist_ok=True)
        trainer.save_model(best_model, self.config["output"]["model_path"])

        print("=== Pipeline Completed Successfully ===")


def parse_args():
    """Allows passing a custom config file path via command line."""
    parser = argparse.ArgumentParser(description="Run the EGT309 ML Pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default="src/config.yaml",
        help="Path to the configuration YAML file."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pipeline = MLPipeline(config_path=args.config)
    pipeline.run()
