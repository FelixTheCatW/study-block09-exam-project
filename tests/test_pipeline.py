import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from src.labels_ml import FEATURES, DatasetBuilder, RevisionDataset
from src.paths import OutputPaths
from src.raw_store import RawStore
from src.regression import BASELINE, RegressionExperiment
from src.text_stats import STOPWORDS, Tokenizer, WordCounter, WordStatistics
from src.validate import Validator

WIKIS = ("ruwiki", "enwiki")


def article(page_id: int, wiki: str, text: str) -> dict:
    return {"page_id": page_id, "wiki": wiki, "title": f"Страница {page_id}", "text": text,
            "html": f"html/{page_id}.html", "sections": 2, "links": 5, "paragraphs": 3,
            "words": len(text.split())}


def articles() -> list:
    rows = []
    for page_id in range(1, 11):
        wiki = "ruwiki" if page_id % 2 == 0 else "enwiki"
        core = "данные большие данные аналитика данные " if wiki == "ruwiki" else "data big data analytics data "
        rows.append(article(page_id, wiki, core * 10))
    return rows


def revisions() -> list:
    rows = []
    for page_id in range(1, 11):
        for number in range(3):
            rows.append({"page_id": page_id, "wiki": "ruwiki", "revid": page_id * 10 + number,
                         "parentid": page_id * 10 + number - 1,
                         "timestamp": f"2026-11-0{page_id % 9 + 1}T0{number}:00:00Z",
                         "user": f"user{number}", "comment": "правка", "size": 100 + number,
                         "minor": False, "anon": number == 2, "bot": False,
                         "tags": ["mw-undo"] if number == 1 else []})
    return rows


def test_tokenizer_drops_stopwords_and_short_words():
    tokenizer = Tokenizer(STOPWORDS["enwiki"])
    assert tokenizer.words("The big data and analytics of a page") == ["big", "data", "analytics", "page"]


def test_word_counter_is_chunk_independent(tmp_path: Path):
    source = tmp_path / "clean.jsonl"
    rows = [{"page_id": row["page_id"], "wiki": row["wiki"], "title": row["title"],
             "text": row["text"]} for row in articles()]
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                      encoding="utf-8")
    counter = WordCounter(source, WIKIS)
    counters_one, _, _ = counter.count(1)
    counters_many, _, _ = counter.count(50)
    assert counters_one == counters_many
    assert counters_one["ruwiki"]["данные"] == 150


def test_word_statistics_summary_and_zipf():
    statistics = WordStatistics(Counter({"данные": 30, "аналитика": 10, "слово": 1}))
    summary = statistics.summary()
    assert summary["tokens"] == 41 and summary["types"] == 3 and summary["hapax"] == 1
    assert list(statistics.zipf()["word"])[:3] == ["данные", "аналитика", "слово"]


def test_validator_rejects_rows_with_reasons():
    validator = Validator()
    rows = [article(1, "ruwiki", "данные " * 50), article(1, "ruwiki", "данные " * 50),
            article(2, "ruwiki", "коротко")]
    clean, rejected = validator.articles(rows)
    assert len(clean) == 1 and len(rejected) == 2
    assert rejected[0]["reason"] == "duplicate_page_id"
    assert rejected[1]["reason"] == "text_too_short"

    revision_rows = [{"page_id": 1, "revid": 7, "wiki": "ruwiki", "timestamp": "2026-11-01T00:00:00Z",
                      "user": "", "comment": "", "size": -5, "tags": []},
                     {"page_id": 99, "revid": 8, "wiki": "ruwiki", "timestamp": "bad-date",
                      "user": "x", "comment": "", "size": 5, "tags": []}]
    clean_revisions, bad_revisions = validator.revisions(revision_rows, {1})
    assert clean_revisions == []
    assert bad_revisions[0]["reason"] == "negative_size; empty_user"
    assert bad_revisions[1]["reason"] == "unknown_page_id; invalid_timestamp"


def test_revision_labels_split_and_baseline():
    dataset = RevisionDataset(revisions(), articles())
    frame = dataset.frame()
    assert frame.loc[frame.revid == 10, "label"].iloc[0] == 1
    assert frame.loc[frame.revid == 12, "label"].isna().all()
    assert dataset.kappa(frame) >= 0

    builder = DatasetBuilder(frame)
    labeled = builder.labeled()
    splits = builder.split(labeled)
    ids = {name: set(part["page_id"]) for name, part in splits.items()}
    assert ids["train"].isdisjoint(ids["valid"])
    assert ids["train"].isdisjoint(ids["test"])
    assert splits["train"]["ts"].max() <= splits["test"]["ts"].min()
    assert set(FEATURES).issubset(labeled.columns)

    metrics = builder.baselines(splits)
    assert set(metrics) == {"dummy_most_frequent", "logistic_regression"}
    assert "f1_reverted" in metrics["dummy_most_frequent"]["valid"]


def regression_revisions() -> list:
    rows, stamp = [], pd.Timestamp("2026-11-01T00:00:00Z")
    for page_id in range(1, 7):
        gap = pd.Timedelta(hours=page_id * 2)
        for number in range(10):
            rows.append({"page_id": page_id, "wiki": "enwiki", "revid": page_id * 100 + number,
                         "parentid": page_id * 100 + number - 1,
                         "timestamp": (stamp + gap * number).isoformat(),
                         "user": f"user{number}", "comment": "правка", "size": 1000 + page_id * 100,
                         "minor": False, "anon": False, "bot": False, "tags": []})
    return rows


def regression_articles() -> list:
    return [article(page_id, "enwiki", "данные " * (page_id * 100)) for page_id in range(1, 7)]


def test_regression_experiment_selects_best_model():
    frame = RevisionDataset(regression_revisions(), regression_articles()).frame()
    result = RegressionExperiment(frame).run()
    table = result["table"]
    assert len(table) == 9
    assert "DummyRegressor_mean_baseline" in set(table["model_name"])
    assert result["best_name"] != BASELINE
    assert table["test_RMSE"].is_monotonic_increasing
    assert table["test_RMSE"].iloc[0] < table["test_RMSE"].iloc[-1]
    assert len(result["predictions"]) == len(result["errors"])


def test_raw_store_writes_reads_and_protects(tmp_path: Path):
    paths = OutputPaths(tmp_path / "output").create()
    store = RawStore(paths)
    manifest = store.write(articles(), articles(), revisions(),
                           [{"url": "api", "target": "A", "attempt": 1, "status": 200}],
                           {"articles": 2})
    assert set(manifest["files"]) == {"stream_changes.jsonl", "articles.jsonl",
                                     "revisions.jsonl", "api_requests.csv"}
    changes, stored_articles, stored_revisions, loaded = store.read()
    assert len(stored_revisions) == 30 and loaded["params"]["articles"] == 2
    assert store.verify() is True
    with pytest.raises(FileExistsError):
        store.write(articles(), articles(), revisions(), [], {"articles": 2})

    (paths.raw / "articles.jsonl").write_text("{}\n", encoding="utf-8")
    assert store.verify() is False
