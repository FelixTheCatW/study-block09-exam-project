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
        response = requests.get(STREAM, headers={"User-Agent": self.user_agent},
                                stream=True, timeout=180)
        for line in response.iter_lines(decode_unicode=True):
            if not line.startswith("data: "):
                continue
            change = json.loads(line[6:])
            key = (change["wiki"], change["page_id"])
            if (change["wiki"] not in self.wikis or change["namespace"] != 0
                    or change["type"] not in ("edit", "new") or key in seen):
                continue
            seen.add(key)
            changes.append({"wiki": change["wiki"], "page_id": change["page_id"],
                            "title": change["title"], "user": change["user"],
                            "bot": bool(change["bot"]), "minor": bool(change["minor"]),
                            "change_type": change["type"], "timestamp": change["timestamp"],
                            "comment": change.get("comment", ""),
                            "rev_new": change["revision"]["new"],
                            "rev_old": change["revision"]["old"]})
            if len(changes) == self.articles:
                break
        response.close()
        return changes
