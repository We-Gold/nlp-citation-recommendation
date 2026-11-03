import logging
import time

import httpx

from openalex_data.config import ApiConfig

log = logging.getLogger(__name__)


class OpenAlexError(Exception):
    def __init__(self, status: int | None, message: str):
        super().__init__(f"OpenAlex request failed ({status}): {message}")
        self.status = status


class BudgetExhausted(OpenAlexError):
    def __init__(self, reset_seconds: int):
        super().__init__(429, f"daily budget exhausted, resets in {reset_seconds / 3600:.1f}h")
        self.reset_seconds = reset_seconds


class OpenAlexClient:
    def __init__(self, config: ApiConfig, api_key: str | None):
        headers = {"User-Agent": "nlp-citation-recommendation"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.config = config
        self.spent_usd = 0.0
        self._http = httpx.Client(
            base_url=config.base_url, headers=headers, timeout=config.timeout_seconds
        )

    def list(self, endpoint: str, params: dict[str, str]) -> dict:
        attempt = 0
        while attempt < self.config.max_retries:
            try:
                response = self._http.get(
                    f"/{endpoint}", params={"per_page": self.config.per_page, **params}
                )
            except httpx.TransportError as error:
                log.warning("Network error on %s: %s", endpoint, error)
                attempt = self._backoff(attempt)
                continue

            # Wait out budget exhaustion without spending a retry attempt
            if response.status_code == 429 and self._budget_exhausted(response):
                self._wait_for_budget(response)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                attempt = self._backoff(attempt)
                continue
            if response.status_code != 200:
                raise OpenAlexError(response.status_code, response.text[:500])

            self.spent_usd += float(response.headers.get("X-RateLimit-Cost-USD", 0))
            return response.json()
        raise OpenAlexError(None, f"gave up on {endpoint} after {attempt} retries")

    def close(self) -> None:
        self._http.close()

    @staticmethod
    def _budget_exhausted(response: httpx.Response) -> bool:
        daily = float(response.headers.get("X-RateLimit-Remaining-USD", 1))
        prepaid = float(response.headers.get("X-RateLimit-Prepaid-Remaining-USD", 0))
        return daily <= 0 and prepaid <= 0

    def _wait_for_budget(self, response: httpx.Response) -> None:
        reset_seconds = int(float(response.headers.get("X-RateLimit-Reset", 3600)))
        if not self.config.wait_for_budget:
            raise BudgetExhausted(reset_seconds)
        log.warning("Daily budget exhausted; sleeping %.1fh until reset", reset_seconds / 3600)

        # Sleep in short steps against the wall clock, since time.sleep pauses while the machine sleeps
        deadline = time.time() + reset_seconds + 60
        while time.time() < deadline:
            time.sleep(min(60, deadline - time.time()))

    @staticmethod
    def _backoff(attempt: int) -> int:
        time.sleep(min(2**attempt, 60))
        return attempt + 1
