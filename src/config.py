from dataclasses import dataclass

API = {
    "ruwiki": "https://ru.wikipedia.org/w/api.php",
    "enwiki": "https://en.wikipedia.org/w/api.php",
}
STREAM = "https://stream.wikimedia.org/v2/stream/recentchange"
MIN_TEXT = 200


@dataclass(frozen=True)
class Settings:
    wikis: tuple[str, ...]
    articles: int
    revisions: int
    delay: float
    user_agent: str
