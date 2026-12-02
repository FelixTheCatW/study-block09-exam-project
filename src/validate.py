import pandas as pd

from src.config import API, MIN_TEXT


class Validator:
    def articles(self, articles: list) -> tuple:
        clean, rejected, seen = [], [], set()
        for row in articles:
            reasons = []
            if row["page_id"] in seen:
                reasons.append("duplicate_page_id")
            if len(row["text"]) < MIN_TEXT:
                reasons.append("text_too_short")
            if not row["title"]:
                reasons.append("empty_title")
            if row["wiki"] not in API:
                reasons.append("unknown_wiki")
            if reasons:
                rejected.append({"page_id": row["page_id"], "wiki": row["wiki"],
                                 "title": row["title"], "reason": "; ".join(reasons)})
                continue
            seen.add(row["page_id"])
            clean.append(row)
        return clean, rejected

    def revisions(self, revisions: list, page_ids: set) -> tuple:
        clean, rejected, seen = [], [], set()
        for row in revisions:
            reasons = []
            if row["revid"] in seen:
                reasons.append("duplicate_revid")
            if row["page_id"] not in page_ids:
                reasons.append("unknown_page_id")
            if row["size"] < 0:
                reasons.append("negative_size")
            if not row["user"]:
                reasons.append("empty_user")
            if pd.isna(pd.to_datetime(row["timestamp"], utc=True, errors="coerce")):
                reasons.append("invalid_timestamp")
            if reasons:
                rejected.append({"revid": row["revid"], "page_id": row["page_id"],
                                 "reason": "; ".join(reasons)})
                continue
            seen.add(row["revid"])
            clean.append(row)
        return clean, rejected
