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
        target = str(params.get("titles", params.get("page", "")))
        for attempt in range(1, 7):
            try:
                response = self.session.get(url, params=params, headers=self.headers, timeout=60)
                status = response.status_code
                self.log.append({"url": url, "target": target, "attempt": attempt, "status": status})
                if status == 200:
                    time.sleep(self.delay)
                    return response.json()
                if status == 429:
                    time.sleep(float(response.headers.get("Retry-After", 15)))
                    continue
            except requests.RequestException:
                self.log.append({"url": url, "target": target, "attempt": attempt, "status": 0})
            time.sleep(self.delay * attempt * 2)
        raise RuntimeError(f"API status {status}")
