import json

import requests

from src.config import STREAM


class StreamSource:
    def __init__(self, wikis: tuple, articles: int, user_agent: str):
        self.wikis = wikis
        self.articles = articles
        self.user_agent = user_agent

    def collect(self) -> list:
        changes, seen = [], set()
        while len(changes) < self.articles:
            try:
                self._read(changes, seen)
            except requests.RequestException:
                continue
        return changes

    def _read(self, changes: list, seen: set) -> None:
        with requests.get(STREAM, headers={"User-Agent": self.user_agent},
                          stream=True, timeout=180) as response:
            for line in response.iter_lines(decode_unicode=True):
                if not line.startswith("data: "):
                    continue
                change = json.loads(line[6:])
                wiki = change.get("wiki")
                if (wiki not in self.wikis or change.get("namespace") != 0
                        or change.get("type") not in ("edit", "new")):
                    continue
                key = (wiki, change["title"])
                if key in seen:
                    continue
                seen.add(key)
                changes.append({"wiki": wiki, "title": change["title"],
                                "user": change.get("user", ""),
                                "bot": bool(change.get("bot")), "minor": bool(change.get("minor")),
                                "change_type": change["type"], "timestamp": change.get("timestamp"),
                                "comment": change.get("comment", ""),
                                "rev_new": change["revision"].get("new", 0),
                                "rev_old": change["revision"].get("old", 0)})
                if len(changes) % 50 == 0:
                    print(f"собрано страниц: {len(changes)}", flush=True)
                if len(changes) == self.articles:
                    return
