import json

import pandas as pd

from src.config import MIN_TEXT, Settings
from src.html_parse import ArticleHtml
from src.http_client import ApiClient
from src.labels_ml import BANNED, FEATURES, DatasetBuilder, RevisionDataset
from src.paths import OutputPaths
from src.raw_store import RawStore
from src.regression import TARGET, RegressionExperiment
from src.report import ReportWriter
from src.stream_source import StreamSource
from src.text_stats import TfidfWords, WordCounter, WordStatistics
from src.validate import Validator
from src.wiki_api import WikipediaApi


class Pipeline:
    def __init__(self, settings: Settings, paths: OutputPaths):
        self.settings = settings
        self.paths = paths
        self.client = ApiClient(settings.user_agent, settings.delay, [])
        self.api = WikipediaApi(self.client)
        self.store = RawStore(paths)
        self.report = ReportWriter(paths)

    def collect(self) -> dict:
        if (self.paths.raw / "source_manifest.json").exists():
            raise FileExistsError("RAW уже собран: сбор в этот каталог запрещён")
        self.store.clear()
        collected = 0
        try:
            for change in StreamSource(self.settings.wikis, self.settings.articles,
                                       self.settings.user_agent).changes():
                self.store.append("stream_changes.jsonl", [change])
                article, revisions = self._fetch(change)
                self.store.append("articles.jsonl", [article])
                self.store.append("revisions.jsonl", revisions)
                collected += 1
                if collected % 25 == 0:
                    print(f"собрано статей: {collected}", flush=True)
        except KeyboardInterrupt:
            print(f"сбор остановлен пользователем: {collected} статей", flush=True)
        params = self._params()
        return self.store.freeze(params, self.client.log)

    def _params(self) -> dict:
        return {"wikis": list(self.settings.wikis), "articles": self.settings.articles,
                "revisions": self.settings.revisions, "stream": "recentchange"}

    def _fetch(self, change: dict) -> tuple:
        page = self.api.page(change["wiki"], change["title"], self.settings.revisions)
        html = self.api.html(change["wiki"], change["title"])
        parsed = ArticleHtml(html)
        text = page["text"] if len(page["text"]) >= MIN_TEXT else parsed.text()
        page_id = page["pageid"]
        name = f'{change["wiki"]}_{change["rev_new"]}.html'
        (self.paths.html / name).write_text(html, encoding="utf-8")
        article = {"page_id": page_id, "wiki": change["wiki"],
                   "title": page["title"] or change["title"], "text": text,
                   "html": f"html/{name}", "sections": len(parsed.sections()),
                   "links": parsed.links(), "paragraphs": parsed.paragraphs(),
                   "words": len(text.split()),
                   "collected_at": pd.Timestamp.now(tz="UTC").isoformat()}
        revisions = [{"page_id": page_id, "wiki": change["wiki"],
                      "revid": revision["revid"],
                      "parentid": revision.get("parentid", 0),
                      "timestamp": revision["timestamp"],
                      "user": revision.get("user", ""),
                      "comment": revision.get("comment", ""),
                      "size": revision.get("size", 0),
                      "minor": bool(revision.get("minor", False)),
                      "anon": bool(revision.get("anon", False)),
                      "bot": bool(change["bot"]) and revision["revid"] == change["rev_new"],
                      "tags": revision.get("tags", [])}
                     for revision in page["revisions"]]
        return article, revisions

    def analyze(self) -> dict:
        if not (self.paths.raw / "source_manifest.json").exists():
            self.store.freeze(self._params(), [])
        changes, articles, revisions, manifest = self.store.read()
        validator = Validator()
        clean_articles, bad_articles = validator.articles(articles)
        page_ids = {row["page_id"] for row in clean_articles}
        clean_revisions, bad_revisions = validator.revisions(revisions, page_ids)
        self._save_clean(changes, clean_articles, clean_revisions, bad_articles, bad_revisions)

        counter = WordCounter(self.paths.processed / "articles_clean.jsonl", self.settings.wikis)
        benchmarks, counters = [], {}
        for chunk in (1, 10, 50):
            counters[chunk], seconds, peak = counter.count(chunk)
            benchmarks.append({"chunk": chunk, "seconds": seconds, "peak_mb": peak})
        pd.DataFrame(benchmarks).to_csv(self.paths.processed / "chunk_benchmarks.csv", index=False)
        if counters[1] != counters[50]:
            raise AssertionError("разный размер чанка дал разные частоты слов")

        stats, zipf = {}, {}
        for wiki in self.settings.wikis:
            statistics = WordStatistics(counters[1][wiki])
            statistics.frequencies().head(200).to_csv(
                self.paths.processed / f"words_{wiki}.csv", index=False)
            zipf[wiki] = statistics.zipf()
            zipf[wiki].to_csv(self.paths.processed / f"zipf_{wiki}.csv", index=False)
            stats[wiki] = statistics.summary()

        tfidf = TfidfWords(clean_articles)
        for wiki in self.settings.wikis:
            tfidf.top(wiki, 200).to_csv(self.paths.processed / f"tfidf_{wiki}.csv", index=False)

        dataset = RevisionDataset(clean_revisions, clean_articles)
        frame = dataset.frame()
        kappa = dataset.kappa(frame)
        builder = DatasetBuilder(frame)
        labeled = builder.labeled()
        splits = builder.split(labeled)
        metrics = builder.baselines(splits)
        labeled.to_csv(self.paths.processed / "ml_dataset.csv", index=False)
        for name, part in splits.items():
            part.to_csv(self.paths.processed / f"{name}.csv", index=False)
        self.report.json("model_metrics.json", {"features": FEATURES, "banned": sorted(BANNED),
                                               "kappa": kappa, "metrics": metrics})

        regression = RegressionExperiment(frame).run()
        regression["table"].to_csv(self.paths.processed / "regression_results.csv", index=False)
        regression["predictions"].to_csv(self.paths.processed / "regression_predictions.csv", index=False)
        regression["errors"].head(20).to_csv(self.paths.processed / "regression_largest_errors.csv",
                                             index=False)
        regression["importance"].to_csv(self.paths.processed / "regression_importance.csv", index=False)
        self.report.json("regression_report.json", {
            "target": TARGET, "rows": regression["rows"], "pages": regression["pages"],
            "best_model": regression["best_name"],
            "metrics": regression["table"].set_index("model_name")[
                ["test_MAE", "test_RMSE", "test_R2", "test_MAE_hours"]].round(4).to_dict("index"),
            "table": regression["table"].to_dict("records")})
        self.report.regression_plots(regression)

        requests = pd.read_csv(self.paths.raw / "api_requests.csv")
        quality = {"params": manifest["params"],
                   "raw": {"articles": len(articles), "revisions": len(revisions),
                           "changes": len(changes)},
                   "clean": {"articles": len(clean_articles), "revisions": len(clean_revisions)},
                   "rejected": {"articles": len(bad_articles), "revisions": len(bad_revisions)},
                   "api": {"requests": int(len(requests)),
                           "statuses": requests["status"].value_counts().to_dict()},
                   "words": stats,
                   "splits": {name: len(part) for name, part in splits.items()},
                   "labels": {str(key): int(value)
                              for key, value in labeled["label"].value_counts().items()},
                   "features": FEATURES,
                   "regression": {"best_model": regression["best_name"],
                                  "rows": regression["rows"],
                                  "pages": regression["pages"],
                                  "best_row": regression["table"].iloc[0].to_dict()}}
        reproducible = self.store.verify() and counters[1] == counters[50]
        repro = {"passed": reproducible, "raw_unchanged": self.store.verify(),
                 "chunk_sizes": [1, 10, 50], "files": manifest["files"]}
        summary = {"status": "passed" if reproducible else "failed",
                   "params": manifest["params"], "raw": quality["raw"],
                   "clean": quality["clean"], "rejected": quality["rejected"],
                   "splits": quality["splits"], "labels": quality["labels"],
                   "words": stats, "kappa": kappa, "metrics": metrics,
                   "regression": quality["regression"],
                   "output": str(self.paths.root)}
        self.report.json("quality_report.json", quality)
        self.report.json("reproducibility_report.json", repro)
        self.report.json("final_summary.json", summary)
        self.report.data_card(quality, manifest["params"])
        self.report.plots(zipf, frame.groupby("hour").size(),
                          labeled["label"].value_counts().sort_index())
        return summary

    def _save_clean(self, changes, clean_articles, clean_revisions, bad_articles, bad_revisions) -> None:
        with (self.paths.processed / "articles_clean.jsonl").open("w", encoding="utf-8") as file:
            for row in clean_articles:
                file.write(json.dumps({"page_id": row["page_id"], "wiki": row["wiki"],
                                       "title": row["title"], "text": row["text"]},
                                      ensure_ascii=False) + "\n")
        pd.DataFrame(clean_articles).drop(columns=["text", "html"]).to_csv(
            self.paths.processed / "articles_clean.csv", index=False)
        pd.DataFrame(clean_revisions).to_csv(self.paths.processed / "revisions_clean.csv", index=False)
        pd.DataFrame(changes).to_csv(self.paths.processed / "stream_changes.csv", index=False)
        pd.DataFrame(bad_articles).to_csv(self.paths.rejected / "articles_rejected.csv", index=False)
        pd.DataFrame(bad_revisions).to_csv(self.paths.rejected / "revisions_rejected.csv", index=False)
