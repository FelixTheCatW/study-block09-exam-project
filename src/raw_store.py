import hashlib
import json
from pathlib import Path

import pandas as pd

from src.paths import OutputPaths


class RawStore:
    def __init__(self, paths: OutputPaths):
        self.paths = paths

    def sha256(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def write(self, changes: list, articles: list, revisions: list, requests: list, params: dict) -> dict:
        manifest_path = self.paths.raw / "source_manifest.json"
        if manifest_path.exists():
            raise FileExistsError("RAW уже собран")
        self._jsonl(self.paths.raw / "stream_changes.jsonl", changes)
        self._jsonl(self.paths.raw / "articles.jsonl", articles)
        self._jsonl(self.paths.raw / "revisions.jsonl", revisions)
        pd.DataFrame(requests).to_csv(self.paths.raw / "api_requests.csv", index=False)
        manifest = {"params": params,
                    "files": {path.name: self.sha256(path) for path in self.paths.raw_data_files()}}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
        return manifest

    def read(self) -> tuple:
        changes = self._read_jsonl(self.paths.raw / "stream_changes.jsonl")
        articles = self._read_jsonl(self.paths.raw / "articles.jsonl")
        revisions = self._read_jsonl(self.paths.raw / "revisions.jsonl")
        manifest = json.loads((self.paths.raw / "source_manifest.json").read_text(encoding="utf-8"))
        return changes, articles, revisions, manifest

    def verify(self) -> bool:
        manifest = json.loads((self.paths.raw / "source_manifest.json").read_text(encoding="utf-8"))
        return all(self.sha256(self.paths.raw / name) == digest
                   for name, digest in manifest["files"].items())

    def _jsonl(self, path: Path, rows: list) -> None:
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def _read_jsonl(self, path: Path) -> list:
        with path.open(encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()]
