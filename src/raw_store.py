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
        if (self.paths.raw / "source_manifest.json").exists():
            raise FileExistsError("RAW уже собран")
        self.append("stream_changes.jsonl", changes)
        self.append("articles.jsonl", articles)
        self.append("revisions.jsonl", revisions)
        return self.freeze(params, requests)

    def append(self, name: str, rows: list) -> None:
        with (self.paths.raw / name).open("a", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()

    def freeze(self, params: dict, requests: list) -> dict:
        manifest_path = self.paths.raw / "source_manifest.json"
        pd.DataFrame(requests, columns=["url", "target", "attempt", "status"]).to_csv(
            self.paths.raw / "api_requests.csv", index=False)
        manifest = {"params": params,
                    "files": {path.name: self.sha256(path) for path in self.paths.raw_data_files()}}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
        return manifest

    def clear(self) -> None:
        for path in self.paths.raw.glob("*.jsonl"):
            path.unlink()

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

    def _read_jsonl(self, path: Path) -> list:
        with path.open(encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()]
