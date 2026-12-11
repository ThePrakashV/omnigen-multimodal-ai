"""Shared setup for the browser (Playwright) tests of Phase 14C.

These tests are opt-in: without OMNIGEN_E2E=1 every test is skipped, so the normal
`python -m pytest -q` never needs a browser or running servers.
"""

import os
import random

import httpx
import pytest

FRONTEND = "http://localhost:3000"
API = "http://127.0.0.1:8000/api/v1"


def _is_up(url: str) -> bool:
    try:
        return httpx.get(url, timeout=5).status_code < 500
    except httpx.HTTPError:
        return False


@pytest.fixture(scope="session", autouse=True)
def e2e_ready():
    if os.environ.get("OMNIGEN_E2E") != "1":
        pytest.skip("browser tests are opt-in: set OMNIGEN_E2E=1 and start both servers")
    if not _is_up(f"{API}/health"):
        pytest.fail("backend is not running on port 8000 (run: python -m src.main)")
    if not _is_up(FRONTEND):
        pytest.fail("frontend is not running on port 3000 (run: npm run dev in frontend)")


@pytest.fixture(autouse=True)
def generous_timeouts(page):
    # `next dev` compiles each page on its first visit, which can take a while.
    page.set_default_timeout(45_000)
    page.set_default_navigation_timeout(60_000)


@pytest.fixture(scope="session")
def account(e2e_ready):
    """A fresh user created through the API (the UI tests then log in as this user)."""
    email = f"e2e-{random.randint(100000, 999999)}@example.com"
    password = "StrongPass123"
    r = httpx.post(
        f"{API}/auth/register",
        json={"email": email, "full_name": "E2E User", "password": password},
        timeout=30,
    )
    assert r.status_code == 201, f"could not create the e2e user: {r.status_code} {r.text[:200]}"
    return email, password