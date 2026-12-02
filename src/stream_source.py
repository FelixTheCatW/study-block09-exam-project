import json
import time

import requests

from src.config import STREAM


class StreamSource:
    def __init__(self, wikis: tuple, articles: int, user_agent: str):
        self.wikis = wikis
        self.articles = articles
        self.user_agent = user_agent

    def changes(self):
        seen, collected = set(), 0
        while self.articles == 0 or collected < self.articles:
            try:
                for change in self._read():
                    key = (change["wiki"], change["title"])
                    if key in seen:
                        continue
                    seen.add(key)
                    collected += 1
                    yield change
                    if self.articles and collected == self.articles:
                        return
            except requests.RequestException:
                time.sleep(2)
                continue

    def _read(self):
        with requests.get(STREAM, headers={"User-Agent": self.user_agent},
                          stream=True, timeout=180) as response:
            if response.status_code != 200:
                raise requests.HTTPError(f"stream status {response.status_code}")
            for line in response.iter_lines(decode_unicode=True):
                if not line.startswith("data: "):
                    continue
                change = json.loads(line[6:])
                wiki = change.get("wiki")
                if (wiki not in self.wikis or change.get("namespace") != 0
                        or change.get("type") not in ("edit", "new")):
                    continue
                yield {"wiki": wiki, "title": change["title"],
                       "user": change.get("user", ""),
                       "bot": bool(change.get("bot")), "minor": bool(change.get("minor")),
                       "change_type": change["type"], "timestamp": change.get("timestamp"),
                       "comment": change.get("comment", ""),
                       "rev_new": change["revision"].get("new", 0),
                       "rev_old": change["revision"].get("old", 0)}
