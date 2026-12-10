from sklearn.model_selection import train_test_split
from maindatacleaner import clean_data, engineer_features, verify_cleaned_data

class Preprocessor:
    def __init__(self, cfg: dict):
        self.cfg = cfg or {}
        self.target_column = self.cfg.get("target_column", "maintenance_required")

    def transform(self, raw_df):
        df = clean_data(
            raw_df,
            target_column=self.target_column,
            config=self.cfg,
        )
        df = engineer_features(
            df,
            enabled=self.cfg.get("engineer_features", True),
            fe_config=self.cfg.get("feature_engineering"),
        )
        verify_cleaned_data(df, target_column=self.target_column)
        return df

    def split_data(self, clean_df):
        target = self.target_column
        drop_cols = [target] + self.cfg.get("drop_columns", ["timestamp", "failure_type"])
        existing_drops = [c for c in drop_cols if c in clean_df.columns]
        X = clean_df.drop(columns=existing_drops)
        y = clean_df[target]
        test_size = self.cfg.get("test_size", 0.2)
        random_state = self.cfg.get("random_state", 42)
        stratify = y if self.cfg.get("stratify", True) else None
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
