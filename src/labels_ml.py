import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

REVERT_TAGS = {"mw-undo", "mw-rollback", "mw-manual-revert", "mw-reverted"}
REVERT_WORDS = {"ruwiki": ("отмена", "откат", "отмен"),
                "enwiki": ("revert", "undo", " rv", "rollback")}
FEATURES = ["delta", "comment_len", "hour", "weekday", "is_anon", "is_ru",
            "page_links", "page_sections", "page_words"]
BANNED = {"label", "label_comment", "next_tags", "next_comment", "size", "ts", "bot"}

if set(FEATURES) & BANNED:
    raise AssertionError("data leakage: будущее поле попало в признаки")


class RevisionDataset:
    def __init__(self, revisions: list, articles: list):
        self.revisions = revisions
        self.articles = articles

    def frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(self.revisions)
        frame["ts"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame = frame.sort_values(["page_id", "ts"]).reset_index(drop=True)
        frame["delta"] = frame.groupby("page_id")["size"].diff().fillna(0).astype(int)
        frame["next_tags"] = frame.groupby("page_id")["tags"].shift(-1)
        frame["next_comment"] = frame.groupby("page_id")["comment"].shift(-1)
        frame["label"] = frame.apply(self._by_tags, axis=1)
        frame["label_comment"] = frame.apply(self._by_comment, axis=1)
        frame["hour"] = frame["ts"].dt.hour
        frame["weekday"] = frame["ts"].dt.day_of_week
        frame["comment_len"] = frame["comment"].str.len()
        frame["is_anon"] = frame["anon"].astype(int)
        frame["is_ru"] = (frame["wiki"] == "ruwiki").astype(int)
        pages = pd.DataFrame(self.articles)[["page_id", "links", "sections", "words"]]
        pages = pages.rename(columns={"links": "page_links", "sections": "page_sections",
                                      "words": "page_words"})
        return frame.merge(pages, on="page_id", how="left")

    def kappa(self, frame: pd.DataFrame) -> float:
        both = frame.dropna(subset=["label", "label_comment"])
        if both["label"].nunique() < 2 or both["label_comment"].nunique() < 2:
            return 0.0
        return round(float(cohen_kappa_score(both["label"].astype(int),
                                            both["label_comment"].astype(int))), 4)

    def _by_tags(self, row: pd.Series):
        if not isinstance(row["next_tags"], list):
            return pd.NA
        return int(bool(REVERT_TAGS & set(row["next_tags"])))

    def _by_comment(self, row: pd.Series):
        if not isinstance(row["next_comment"], str):
            return pd.NA
        comment = row["next_comment"].lower()
        return int(any(word in comment for word in REVERT_WORDS[row["wiki"]]))


class DatasetBuilder:
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame

    def labeled(self) -> pd.DataFrame:
        return self.frame.loc[self.frame["label"].notna()].reset_index(drop=True)

    def split(self, frame: pd.DataFrame) -> dict:
        pages = frame.groupby("page_id")["ts"].min().sort_values().index
        train_end = int(len(pages) * 0.6)
        valid_end = int(len(pages) * 0.8)
        parts = {"train": pages[:train_end], "valid": pages[train_end:valid_end],
                 "test": pages[valid_end:]}
        return {name: frame[frame["page_id"].isin(ids)].copy() for name, ids in parts.items()}

    def baselines(self, splits: dict) -> dict:
        models = {"dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
                  "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced")}
        metrics = {}
        for name, model in models.items():
            model.fit(splits["train"][FEATURES], splits["train"]["label"].astype(int))
            metrics[name] = {}
            for part in ("valid", "test"):
                truth = splits[part]["label"].astype(int)
                prediction = model.predict(splits[part][FEATURES])
                metrics[name][part] = {"accuracy": round(float(accuracy_score(truth, prediction)), 4),
                                       "f1_reverted": round(float(f1_score(truth, prediction,
                                                                          zero_division=0)), 4)}
        return metrics
