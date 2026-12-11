from sklearn.model_selection import train_test_split
from maindatacleaner import clean_data, engineer_features, verify_cleaned_data

class Preprocessor:
    """goldilocks pipeline adapter connecting config-driven cleaning, feature engineering, and train/test splitting."""
    def __init__(self, cfg: dict):
        # Store preprocessing settings from MLPipelineConfig and default target to 'maintenance_required'
        self.cfg = cfg or {}
        self.target_column = self.cfg.get("target_column", "maintenance_required")

    def transform(self, raw_df):
        """Run data cleaning, feature engineering, and sanity verification"""
        df = clean_data(
            # Step 1: Deduplicate rows, normalize strings/bounds, and impute missing values per machine
            raw_df,
            target_column=self.target_column,
            config=self.cfg,
        )
        df = engineer_features(
            # Step 2: Generate domain ratios and per-machine baseline deviations when enabled
            df,
            enabled=self.cfg.get("engineer_features", True),
            fe_config=self.cfg.get("feature_engineering"),
        )
        # Step 3: Assert zero nulls, zero duplicates, and valid bounds before splitting
        verify_cleaned_data(df, target_column=self.target_column)
        return df

    def split_data(self, clean_df):
        """Separates features/targets, drop non-model columns, and performs a stratified train/test split on data."""
        target = self.target_column
        # target and non-numeric/leakage columns ('timestamp', 'failure_type') # Exclude target and non-numeric/leakage columns ('timestamp', 'failure_type') excluded from feature matrix
        drop_cols = [target] + self.cfg.get("drop_columns", ["timestamp", "failure_type"])
        existing_drops = [c for c in drop_cols if c in clean_df.columns]
        X = clean_df.drop(columns=existing_drops)
        y = clean_df[target]

        # stratification preserves the ~80/20 target class distribution across train and test sets for preprocessing
        test_size = self.cfg.get("test_size", 0.2)
        random_state = self.cfg.get("random_state", 42)
        stratify = y if self.cfg.get("stratify", True) else None
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
