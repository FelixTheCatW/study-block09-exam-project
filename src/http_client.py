import time

import requests


class ApiClient:
    def __init__(self, user_agent: str, delay: float, log: list):
        self.headers = {"User-Agent": user_agent}
        self.delay = delay
        self.log = log
        self.session = requests.Session()

    def get(self, url: str, params: dict) -> dict:
        status = 0
        for attempt in range(1, 5):
            response = self.session.get(url, params=params, headers=self.headers, timeout=30)
            status = response.status_code
            self.log.append({"url": url, "target": str(params.get("titles", params.get("page", ""))),
                             "attempt": attempt, "status": status})
            time.sleep(self.delay * attempt if status == 429 else self.delay)
            if status == 200:
                return response.json()
        raise RuntimeError(f"API status {status}")
