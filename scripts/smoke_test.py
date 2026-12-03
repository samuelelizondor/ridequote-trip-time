"""Smoke test a running RideQuote API: is it up, is it the right release, does it quote?

Checks, in order:
1. GET /health answers 200 (a model is loaded). A sleeping or starting service (no answer, 503)
   is asked again every --interval seconds until --timeout
2. With --expect-commit: /health reports that commit, so the NEW release is live, not the old one
3. With --expect-model-version: /health reports that model, so the image carries the promoted one
4. POST /predict with scripts/sample_request.json answers 200 with one positive trip time per
   booking, in order, from the same model /health reports

Usage
- Local or Docker: python scripts/smoke_test.py --url http://127.0.0.1:8000
- Live (Render):   python scripts/smoke_test.py --url https://<service>.onrender.com --timeout 600
- Release job:     add --expect-commit <sha> --expect-model-version trip_time_model:v1
Used by: .github/workflows/deploy.yml, on the container before it is pushed and on Render after.
Python standard library only, so it runs on any machine without installing anything.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SAMPLE_REQUEST = Path(__file__).resolve().parent / "sample_request.json"


class SmokeTestError(Exception):
    """A check failed: the release must not go ahead (or must be rolled back)."""


def send_request(url: str, payload: dict | None = None, timeout: int = 60) -> tuple:
    """GET url, or POST payload as JSON; return (status, body, headers), never raise.

    status is 0 when nothing answered (asleep, starting, wrong address); body is the parsed JSON,
    or the raw text when it is not JSON.
    """
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, text, headers = response.status, response.read(), response.headers
    except urllib.error.HTTPError as error:
        status, text, headers = error.code, error.read(), error.headers
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        return 0, str(error), {}
    try:
        body = json.loads(text)
    except ValueError:
        body = text.decode("utf-8", errors="replace")
    return status, body, dict(headers)


def load_payload(path: Path = SAMPLE_REQUEST) -> dict:
    """The /predict request the smoke test sends (the same file /docs users try)."""
    return json.loads(path.read_text(encoding="utf-8"))


def wait_until_healthy(
    base_url: str,
    expect_commit: str,
    timeout: int,
    interval: int,
    send=send_request,
    sleep=time.sleep,
    clock=time.monotonic,
) -> dict:
    """Ask /health until it answers 200 on the expected commit; return its body.

    Raises SmokeTestError when the timeout passes first (the last answer is in the message).
    """
    deadline = clock() + timeout
    while True:
        status, body, _ = send(f"{base_url}/health")
        commit = body.get("git_commit", "?") if isinstance(body, dict) else "?"
        print(f"/health -> {status or 'no answer'} | commit {commit}", flush=True)
        if status == 200 and expect_commit in ("", commit):
            return body
        if clock() >= deadline:
            wanted = f" on commit {expect_commit}" if expect_commit else ""
            raise SmokeTestError(
                f"not healthy{wanted} after {timeout} s; last answer {status}: {body}"
            )
        sleep(
            interval
        )  # free Render services sleep when idle: waking takes about a minute


def check_quotes(
    base_url: str, payload: dict, model_version: str, send=send_request
) -> str:
    """POST payload to /predict; check one positive quote per booking, in order, from
    model_version. Returns the correlation ID, to find the request in the server log."""
    status, body, headers = send(f"{base_url}/predict", payload)
    if status != 200:
        raise SmokeTestError(f"/predict answered {status}: {body}")
    quotes, bookings = body["predictions"], payload["bookings"]
    if [quote["trip_id"] for quote in quotes] != [b["trip_id"] for b in bookings]:
        raise SmokeTestError(
            f"{len(quotes)} quotes for {len(bookings)} bookings: {quotes}"
        )
    for quote in quotes:
        minutes = quote["predicted_duration_min"]
        if not isinstance(minutes, (int, float)) or minutes <= 0:
            raise SmokeTestError(
                f"{quote['trip_id']}: {minutes!r} is not a positive number of minutes"
            )
    if body["model_version"] != model_version:
        raise SmokeTestError(
            f"/predict used {body['model_version']} but /health reports {model_version}"
        )
    headers = {name.lower(): value for name, value in headers.items()}
    minutes = [quote["predicted_duration_min"] for quote in quotes]
    correlation_id = headers.get("x-correlation-id", "none")
    print(
        f"/predict -> 200 | {len(quotes)} quotes {minutes} min | correlation id {correlation_id}"
    )
    return correlation_id


def run(
    argv: list[str] | None = None,
    send=send_request,
    sleep=time.sleep,
    clock=time.monotonic,
) -> None:
    """Run every check; raise SmokeTestError at the first failure.

    send, sleep and clock are the network and the clock; tests replace them.
    """
    parser = argparse.ArgumentParser(description="Smoke test the RideQuote API")
    parser.add_argument(
        "--url", required=True, help="base URL, e.g. http://127.0.0.1:8000"
    )
    parser.add_argument(
        "--expect-commit", default="", help="commit /health must report"
    )
    parser.add_argument(
        "--expect-model-version", default="", help="model /health must report"
    )
    parser.add_argument(
        "--timeout", type=int, default=120, help="seconds to wait for /health"
    )
    parser.add_argument(
        "--interval", type=int, default=10, help="seconds between /health calls"
    )
    args = parser.parse_args(argv)
    base_url = args.url.rstrip("/")

    health = wait_until_healthy(
        base_url, args.expect_commit, args.timeout, args.interval, send, sleep, clock
    )
    model_version = health["model_version"]
    print(f"Healthy | model {model_version} | commit {health['git_commit']}")
    if args.expect_model_version and model_version != args.expect_model_version:
        raise SmokeTestError(
            f"the service serves {model_version}, expected {args.expect_model_version}"
        )
    check_quotes(base_url, load_payload(), model_version, send)
    print("SMOKE TEST PASSED")


def main() -> None:
    """Command line entry: a failed check ends the workflow step with its reason."""
    try:
        run()
    except SmokeTestError as error:
        sys.exit(f"SMOKE TEST FAILED: {error}")


if __name__ == "__main__":
    main()
