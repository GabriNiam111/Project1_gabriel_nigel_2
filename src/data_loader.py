from maindatacleaner import ingest_data


class DataLoader:
    def __init__(self, cfg: dict):
        self.cfg = cfg or {}

    def load_data(self):
        csv_path = self.cfg.get("csv_path") or self.cfg.get("path")
        if not csv_path:
            raise KeyError("Missing 'csv_path' in config['data'].")
        return ingest_data(csv_path)