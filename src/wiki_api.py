from src.config import API
from src.http_client import ApiClient


class WikipediaApi:
    def __init__(self, client: ApiClient):
        self.client = client

    def page(self, wiki: str, title: str, revisions: int) -> dict:
        params = {"action": "query", "prop": "extracts|revisions", "explaintext": 1,
                  "exsectionformat": "plain", "exlimit": 1, "redirects": 1,
                  "titles": title, "rvprop": "ids|timestamp|user|comment|size|flags|tags",
                  "rvlimit": revisions, "format": "json", "formatversion": 2}
        answer = self.client.get(API[wiki], params)
        page = answer["query"]["pages"][0]
        return {"pageid": page.get("pageid", 0), "title": page.get("title", ""),
                "text": page.get("extract", ""),
                "revisions": page.get("revisions", []), "missing": "missing" in page}

    def html(self, wiki: str, title: str) -> str:
        params = {"action": "parse", "page": title, "prop": "text", "redirects": 1,
                  "format": "json", "formatversion": 2}
        answer = self.client.get(API[wiki], params)
        return answer["parse"]["text"] if "parse" in answer else ""
