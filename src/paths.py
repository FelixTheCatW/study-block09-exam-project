from pathlib import Path


class OutputPaths:
    def __init__(self, root: Path):
        self.root = root
        self.raw = root / "raw"
        self.html = self.raw / "html"
        self.processed = root / "processed"
        self.rejected = root / "rejected"
        self.reports = root / "reports"

    def create(self) -> "OutputPaths":
        for folder in (self.raw, self.html, self.processed, self.rejected, self.reports):
            folder.mkdir(parents=True, exist_ok=True)
        return self

    def raw_data_files(self) -> list[Path]:
        return sorted(self.raw.glob("*.jsonl")) + sorted(self.raw.glob("*.csv"))
