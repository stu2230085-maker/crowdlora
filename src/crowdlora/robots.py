"""Polite HTTP helper enforcing robots.txt and rate limits."""

from __future__ import annotations

import time
from typing import Self
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

USER_AGENT = "CrowdLoRA/0.1 (+https://github.com/stu2230085-maker/crowdlora; open-source distributed LoRA CLI)"


class PoliteHttpClient:
    """HTTP client that respects robots.txt and per-host request intervals."""

    def __init__(self, min_interval_sec: float = 0.8, timeout_sec: float = 20.0) -> None:
        self.min_interval_sec = min_interval_sec
        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=timeout_sec,
            follow_redirects=True,
        )
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._last_request_at: dict[str, float] = {}

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _throttle(self, host: str) -> None:
        last = self._last_request_at.get(host)
        if last is not None:
            elapsed = time.monotonic() - last
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
        self._last_request_at[host] = time.monotonic()

    def is_allowed(self, url: str) -> bool:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            parser = RobotFileParser()
            parser.set_url(robots_url)
            try:
                self._throttle(parsed.netloc)
                resp = self._client.get(robots_url)
                if resp.status_code == 200:
                    parser.parse(resp.text.splitlines())
                    self._robots_cache[origin] = parser
                elif resp.status_code in (401, 403):
                    self._robots_cache[origin] = None
                    return False
                else:
                    # 404 or missing robots.txt allows access per RFC 9309
                    parser.parse([])
                    self._robots_cache[origin] = parser
            except httpx.HTTPError:
                # Fail closed on network failure checking robots.txt
                return False

        cached = self._robots_cache.get(origin)
        if cached is None:
            return False
        return cached.can_fetch(USER_AGENT, url)

    def get_json(self, url: str, params: dict[str, str | int] | None = None) -> dict:
        req = self._client.build_request("GET", url, params=params)
        target_url = str(req.url)
        if not self.is_allowed(target_url):
            raise PermissionError(f"Blocked by robots.txt policy: {target_url}")

        host = urlparse(target_url).netloc
        last_exc: Exception | None = None
        for attempt in range(3):
            self._throttle(host)
            try:
                resp = self._client.send(req)
                if resp.status_code in (429, 503):
                    retry_after = float(resp.headers.get("Retry-After", 2.0 * (attempt + 1)))
                    time.sleep(min(retry_after, 10.0))
                    continue
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPError as exc:
                last_exc = exc
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"HTTP GET failed after retries for {target_url}: {last_exc}")
