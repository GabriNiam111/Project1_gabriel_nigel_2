from maindatacleaner import ingest_data


class DataLoader:
    """Thin pipeline adapter that resolves the dataset path and delegates CSV ingestion."""
    def __init__(self, cfg: dict):
        # Store the data section of the pipeline config (defaulting to an empty dict if None)
        self.cfg = cfg or {}

    def load_data(self):
        # Support both 'csv_path' and 'path' keys so YAML/dict configs can both be supported
        csv_path = self.cfg.get("csv_path") or self.cfg.get("path")
        if not csv_path:
            raise KeyError("Missing 'csv_path' in config['data'].")
        # ingest_data reused from maindatacleaner.py to make file existence checks easier to perform
        return ingest_data(csv_path)