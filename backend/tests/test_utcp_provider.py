from utcp_http.http_call_template import HttpCallTemplate

from src.api.routes.utcp import build_manual, reading_minutes, slugify_text

MANUAL_URL = "/api/v1/utcp/manual"
SLUG_URL = "/api/v1/utcp/tools/slugify"
READING_URL = "/api/v1/utcp/tools/reading-time"


# ---------- pure functions ----------

def test_slugify_text():
    assert slugify_text("Hello, OmniGen World!") == "hello-omnigen-world"
    assert slugify_text("  Café  Münster ") == "cafe-munster"
    assert slugify_text("a---b___c") == "a-b-c"


def test_slugify_text_without_letters_is_empty():
    assert slugify_text("!!! ???") == ""


def test_reading_minutes():
    assert reading_minutes(0) == 0
    assert reading_minutes(1) == 1
    assert reading_minutes(200) == 1
    assert reading_minutes(201) == 2


def test_build_manual_handles_a_trailing_slash():
    manual = build_manual("http://example.com/")
    url = manual["tools"][0]["tool_call_template"]["url"]
    assert url == "http://example.com/api/v1/utcp/tools/slugify"


# ---------- the manual (the visiting card) ----------

def test_manual_is_public_and_has_the_basic_fields(client):
    response = client.get(MANUAL_URL)
    assert response.status_code == 200
    body = response.json()
    assert body["manual_version"] == "1.0.0"
    assert body["utcp_version"] == "1.0.1"
    assert [t["name"] for t in body["tools"]] == ["slugify", "reading_time"]


def test_manual_urls_use_the_host_of_the_request(client):
    for tool in client.get(MANUAL_URL).json()["tools"]:
        url = tool["tool_call_template"]["url"]
        assert url.startswith("http://testserver/api/v1/utcp/tools/")


def test_manual_call_templates_are_valid_utcp_http_templates(client):
    for tool in client.get(MANUAL_URL).json()["tools"]:
        template = HttpCallTemplate(**tool["tool_call_template"])
        assert template.http_method == "GET"
        assert template.url == tool["tool_call_template"]["url"]


def test_manual_inputs_require_text(client):
    for tool in client.get(MANUAL_URL).json()["tools"]:
        assert tool["inputs"]["required"] == ["text"]
        assert tool["inputs"]["properties"]["text"]["type"] == "string"


def test_every_url_in_the_manual_is_a_real_endpoint(client):
    for tool in client.get(MANUAL_URL).json()["tools"]:
        path = tool["tool_call_template"]["url"].replace("http://testserver", "")
        response = client.get(path, params={"text": "hello world"})
        assert response.status_code == 200, tool["name"]


# ---------- the two tools ----------

def test_slugify_endpoint(client):
    response = client.get(SLUG_URL, params={"text": "Hello, OmniGen World!"})
    assert response.status_code == 200
    assert response.json() == {"slug": "hello-omnigen-world"}


def test_reading_time_endpoint(client):
    response = client.get(READING_URL, params={"text": "word " * 400})
    assert response.status_code == 200
    assert response.json() == {"words": 400, "minutes": 2}


def test_reading_time_of_blank_text_is_zero(client):
    response = client.get(READING_URL, params={"text": "   "})
    assert response.status_code == 200
    assert response.json() == {"words": 0, "minutes": 0}


def test_tools_validate_their_input(client):
    for url in (SLUG_URL, READING_URL):
        assert client.get(url).status_code == 422
        assert client.get(url, params={"text": ""}).status_code == 422
        assert client.get(url, params={"text": "x" * 2001}).status_code == 422