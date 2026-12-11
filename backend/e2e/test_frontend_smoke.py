"""Browser smoke tests of the OmniGen frontend (Phase 14C, Playwright + Chromium).

Run (backend and frontend already running):
    set OMNIGEN_E2E=1
    python -m pytest e2e -q
"""

import random

from playwright.sync_api import Page, expect

FRONTEND = "http://localhost:3000"
GUARDED_PAGES = ["/chat", "/vision", "/images", "/data", "/agents"]


def ui_login(page: Page, email: str, password: str) -> None:
    page.goto(f"{FRONTEND}/login", wait_until="networkidle")
    page.get_by_label("Email").fill(email)
    page.get_by_label("Password").fill(password)
    page.get_by_role("button", name="Login", exact=True).click()
    page.wait_for_url("**/chat")


def test_root_redirects_to_login_when_logged_out(page: Page):
    page.goto(FRONTEND)
    page.wait_for_url("**/login")


def test_guarded_pages_redirect_to_login_when_logged_out(page: Page):
    for path in GUARDED_PAGES:
        page.goto(f"{FRONTEND}{path}")
        page.wait_for_url("**/login")


def test_login_page_shows_the_form(page: Page):
    page.goto(f"{FRONTEND}/login", wait_until="networkidle")
    expect(page.get_by_role("heading", name="Sign in to OmniGen")).to_be_visible()
    expect(page.get_by_label("Email")).to_be_visible()
    expect(page.get_by_label("Password")).to_be_visible()
    expect(page.get_by_role("button", name="Login", exact=True)).to_be_visible()
    expect(page.get_by_role("link", name="Register")).to_be_visible()


def test_wrong_password_shows_an_error_and_stays_on_login(page: Page, account):
    email, _ = account
    page.goto(f"{FRONTEND}/login", wait_until="networkidle")
    page.get_by_label("Email").fill(email)
    page.get_by_label("Password").fill("WrongPass999")
    page.get_by_role("button", name="Login", exact=True).click()
    expect(page.get_by_role("alert")).to_be_visible()
    assert page.url.rstrip("/").endswith("/login")


def test_register_creates_an_account_and_opens_chat(page: Page):
    email = f"e2e-ui-{random.randint(100000, 999999)}@example.com"
    page.goto(f"{FRONTEND}/register", wait_until="networkidle")
    page.get_by_label("Full name").fill("E2E Browser User")
    page.get_by_label("Email").fill(email)
    page.get_by_label("Password").fill("StrongPass123")
    page.get_by_role("button", name="Register", exact=True).click()
    page.wait_for_url("**/chat")


def test_logged_in_user_can_open_every_page_without_errors(page: Page, account):
    email, password = account
    js_errors: list[str] = []
    server_errors: list[str] = []
    page.on("pageerror", lambda exc: js_errors.append(str(exc)))
    page.on(
        "response",
        lambda r: server_errors.append(f"{r.status} {r.url}") if r.status >= 500 else None,
    )

    ui_login(page, email, password)
    for path in GUARDED_PAGES:
        page.goto(f"{FRONTEND}{path}", wait_until="networkidle")
        assert page.url.rstrip("/").endswith(path), f"{path} redirected to {page.url}"
        expect(page.locator("body")).to_be_visible()

    assert js_errors == [], f"uncaught JavaScript errors: {js_errors}"
    assert server_errors == [], f"server errors (5xx): {server_errors}"