from bs4 import BeautifulSoup


class ArticleHtml:
    def __init__(self, html: str):
        self.soup = BeautifulSoup(html, "html.parser")
        self.body = self.soup.select_one("div.mw-parser-output")

    def sections(self) -> list:
        if self.body is None:
            return []
        rows = []
        for heading in self.body.select("div.mw-heading"):
            tag = heading.select_one("h2, h3, h4, h5, h6")
            if tag is None:
                continue
            parts = []
            for node in heading.next_siblings:
                if hasattr(node, "get") and "mw-heading" in (node.get("class") or []):
                    break
                parts.append(node.get_text(" ", strip=True))
            rows.append({"level": int(tag.name[1]), "section": tag.get_text(" ", strip=True),
                         "text": " ".join(parts).strip()})
        return rows

    def text(self) -> str:
        return "\n".join(row["text"] for row in self.sections())

    def links(self) -> int:
        return len(self.body.select("a[href^='/wiki/']")) if self.body else 0

    def paragraphs(self) -> int:
        return len(self.body.select("p")) if self.body else 0
