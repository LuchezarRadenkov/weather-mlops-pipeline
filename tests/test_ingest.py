import pytest
import requests

from weather_mlops import ingest

CITIES = {"Sofia": [42.70, 23.32], "Varna": [43.21, 27.92], "Ruse": [43.85, 25.97]}
MINUTELY = "Minutely API request limit exceeded. Please try again in one minute."


class FakeResponse:
    def __init__(self, status=200, text=""):
        self.status_code, self.text, self.ok = status, text, status < 400

    def json(self):
        return {"daily": {"time": ["2026-01-01"], **{v: [1.0] for v in ingest.DAILY_VARS}}}


@pytest.fixture
def api(monkeypatch):
    """Фалшиво API: връща подадените отговори подред, после 200. Записва паузите вместо да чака."""
    queue, calls, sleeps = [], [], []

    def get(url, **kw):
        calls.append(kw["params"])
        item = queue.pop(0) if queue else FakeResponse()
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(ingest.requests, "get", get)
    monkeypatch.setattr(ingest.time, "sleep", sleeps.append)
    return queue, calls, sleeps


def test_requests_stay_under_minutely_limit(api):
    _, calls, sleeps = api
    df = ingest.fetch_open_meteo(CITIES, "2015-01-01", "2026-12-15")
    assert list(df.city) == list(CITIES) and len(calls) == 3
    weight = ingest._call_weight("2015-01-01", "2026-12-15")
    assert weight == pytest.approx(312, abs=1)
    assert len(sleeps) == 2 and all(weight * 60 / s <= 600 for s in sleeps)


@pytest.mark.parametrize("problem", [
    FakeResponse(429, MINUTELY), FakeResponse(503), requests.ConnectionError(), requests.Timeout(),
])
def test_temporary_error_is_retried(api, problem):
    queue, calls, sleeps = api
    queue.append(problem)
    df = ingest.fetch_open_meteo({"Sofia": CITIES["Sofia"]}, "2026-01-01", "2026-01-01")
    assert len(df) == 1 and len(calls) == 2 and sleeps == [ingest.RETRY_WAIT_S]


@pytest.mark.parametrize("response, attempts", [
    (FakeResponse(429, MINUTELY), ingest.MAX_ATTEMPTS),
    (FakeResponse(429, "Daily API request limit exceeded. Please try again tomorrow."), 1),
    (FakeResponse(400, "bad parameter"), 1),
])
def test_permanent_error_is_raised_with_reason(api, response, attempts):
    queue, calls, _ = api
    queue.extend([response] * 10)
    with pytest.raises(requests.HTTPError, match=response.text[:10]):
        ingest.fetch_open_meteo(CITIES, "2026-01-01", "2026-01-01")
    assert len(calls) == attempts
