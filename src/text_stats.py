import json
import re
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

WORD = re.compile(r"[a-zа-яё]+")
STOPWORDS = {
    "ruwiki": set("и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по "
                  "только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если "
                  "уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей "
                  "может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз "
                  "тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом "
                  "один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец "
                  "два об другой хоть после над больше тот через эти нас про всего них какая много "
                  "разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя "
                  "такой им более всегда конечно всю между это также который".split()),
    "enwiki": set("the of and to in a is that for it as was with be by on not he this are or his "
                  "from at which but have an they you were her she there one all we their has had "
                  "will would can if been more when who its no them than into other some these may "
                  "so up out what about time could only like do over such also back any after most "
                  "many new man use used using first two".split()),
}


class Tokenizer:
    def __init__(self, stops: set):
        self.stops = stops

    def words(self, text: str) -> list:
        return [word for word in WORD.findall(text.lower())
                if len(word) > 2 and word not in self.stops]


class WordCounter:
    def __init__(self, source: Path, wikis: tuple):
        self.source = source
        self.wikis = wikis

    def count(self, chunk: int) -> tuple:
        counters = {wiki: Counter() for wiki in self.wikis}
        tokenizers = {wiki: Tokenizer(STOPWORDS[wiki]) for wiki in self.wikis}
        tracemalloc.start()
        start = time.perf_counter()
        with self.source.open(encoding="utf-8") as file:
            while True:
                lines = [line for line in (file.readline() for _ in range(chunk)) if line]
                if not lines:
                    break
                for line in lines:
                    row = json.loads(line)
                    counters[row["wiki"]].update(tokenizers[row["wiki"]].words(row["text"]))
        seconds = round(time.perf_counter() - start, 3)
        peak = round(tracemalloc.get_traced_memory()[1] / 1048576, 2)
        tracemalloc.stop()
        return counters, seconds, peak


class WordStatistics:
    def __init__(self, counter: Counter):
        self.counter = counter

    def frequencies(self) -> pd.DataFrame:
        total = sum(self.counter.values())
        return pd.DataFrame([{"rank": rank, "word": word, "count": count,
                              "share": round(count / total, 6)}
                             for rank, (word, count) in enumerate(self.counter.most_common(), 1)])

    def summary(self) -> dict:
        counts = sorted(self.counter.values(), reverse=True)
        tokens = sum(counts)
        hapax = sum(1 for count in counts if count == 1)
        return {"tokens": tokens, "types": len(counts), "hapax": hapax,
                "hapax_share": round(hapax / len(counts), 4),
                "ttr": round(len(counts) / tokens, 6)}

    def zipf(self) -> pd.DataFrame:
        frame = self.frequencies().head(1000)
        slope, intercept = np.polyfit(np.log(frame["rank"]), np.log(frame["count"]), 1)
        return frame.assign(fit=np.exp(intercept) * frame["rank"] ** slope)


class TfidfWords:
    def __init__(self, documents: list):
        self.documents = documents

    def top(self, wiki: str, limit: int) -> pd.DataFrame:
        texts = [row["text"] for row in self.documents if row["wiki"] == wiki]
        vectorizer = TfidfVectorizer(min_df=3, max_features=2000,
                                     stop_words=sorted(STOPWORDS[wiki]),
                                     token_pattern=r"[a-zа-яё]{3,}")
        matrix = vectorizer.fit_transform(texts)
        mean = np.asarray(matrix.mean(axis=0)).ravel()
        names = vectorizer.get_feature_names_out()
        order = mean.argsort()[::-1][:limit]
        return pd.DataFrame([{"word": names[index], "tfidf": round(float(mean[index]), 6)}
                             for index in order])
