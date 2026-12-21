import pytest
import respx
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import (
    IBUPROFEN,
    NAME_URL,
    ScriptedLLM,
    make_settings,
    plan_json,
    pubchem_body,
    synth_json,
)

KEY = {"X-API-Key": "s3cret"}


def settings(**over):
    base = {
        "app_password": "s3cret",
        "rate_limit_screen": "1000/minute",
        "rate_limit_auth": "1000/minute",
        "telemetry_db_path": ":memory:",
        "allowed_origins": "https://app.example.com",
        "daily_budget_usd": 100.0,
    }
    base.update(over)
    return make_settings(**base)


def llm():
    return ScriptedLLM(
        planner=[plan_json([("ibuprofen", "name", "ibuprofen")], rank=False)],
        synthesis=[synth_json()],
    )


@pytest.fixture
def client_factory():
    clients = []

    def _make(llm_obj=None, **over):
        c = TestClient(create_app(settings(**over), llm_obj or llm()))
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


def mock_ibuprofen(router):
    router.get(NAME_URL.format("ibuprofen")).respond(200, json=pubchem_body(3672, IBUPROFEN, "Ibuprofen"))


def test_health_is_public(client_factory):
    assert client_factory().get("/api/health").json() == {"status": "ok"}


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_screen_requires_the_password(client_factory, headers):
    r = client_factory().post("/api/screen", json={"query": "screen ibuprofen"}, headers=headers)
    assert r.status_code == 401 and "s3cret" not in r.text


def test_unconfigured_password_disables_the_api(client_factory):
    c = client_factory(app_password="")
    assert c.post("/api/screen", json={"query": "x"}, headers=KEY).status_code == 503


def test_auth_check(client_factory):
    c = client_factory()
    assert c.post("/api/auth/check", headers=KEY).json() == {"ok": True}
    assert c.post("/api/auth/check", headers={"X-API-Key": "nope"}).status_code == 401


def test_screen_end_to_end_and_telemetry_recorded(client_factory):
    c = client_factory()
    with respx.mock(assert_all_called=False) as router:
        mock_ibuprofen(router)
        r = c.post("/api/screen", json={"query": "screen ibuprofen"}, headers=KEY)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["telemetry"]["llm_calls"] == 2
    assert body["telemetry"]["usd"] > 0
    assert list(body["compounds"][0]["checks"]) == ["lipinski", "veber", "qed"]
    assert "<svg" in body["compounds"][0]["svg"]

    live = c.get("/api/audit/live", headers=KEY).json()
    assert live["requests"] == 1 and live["by_status"] == {"ok": 1}
    assert live["spent_today_usd"] == pytest.approx(body["telemetry"]["usd"])
    # The user's text is never stored.
    rows = c.app.state.recorder._conn.execute("SELECT * FROM runs").fetchall()
    assert "ibuprofen" not in str(rows)


def test_audit_endpoints_require_the_password(client_factory):
    c = client_factory()
    assert c.get("/api/audit/live").status_code == 401
    assert c.get("/api/audit/evals").status_code == 401


def test_query_length_is_capped(client_factory):
    r = client_factory().post("/api/screen", json={"query": "x" * 501}, headers=KEY)
    assert r.status_code == 422
    assert client_factory().post("/api/screen", json={"query": ""}, headers=KEY).status_code == 422


def test_screen_rate_limit(client_factory):
    c = client_factory(rate_limit_screen="3/minute")
    codes = [
        c.post("/api/screen", json={"query": "x"}, headers={"X-API-Key": "bad"}).status_code for _ in range(5)
    ]
    assert codes == [401, 401, 401, 429, 429]  # wrong-password attempts are throttled too


def test_password_guessing_is_throttled(client_factory):
    c = client_factory(rate_limit_auth="5/minute")
    codes = [c.post("/api/auth/check", headers={"X-API-Key": f"g{i}"}).status_code for i in range(7)]
    assert codes[:5] == [401] * 5 and codes[5:] == [429, 429]
    assert c.post("/api/auth/check", headers=KEY).status_code == 429  # even the right one is blocked


def test_forwarded_for_ignored_unless_trusted(client_factory):
    c = client_factory(rate_limit_auth="2/minute")
    codes = [
        c.post("/api/auth/check", headers={"X-API-Key": "bad", "X-Forwarded-For": f"1.1.1.{i}"}).status_code
        for i in range(4)
    ]
    assert codes == [401, 401, 429, 429]  # spoofing the header does not reset the bucket


def test_forwarded_for_buckets_clients_when_trusted(client_factory):
    c = client_factory(rate_limit_auth="2/minute", trust_forwarded_for=True)
    codes = [
        c.post(
            "/api/auth/check", headers={"X-API-Key": "bad", "X-Forwarded-For": f"9.9.9.{i // 2}"}
        ).status_code
        for i in range(4)
    ]
    assert codes == [401, 401, 401, 401]


def test_exhausted_budget_returns_503_with_structured_error(client_factory):
    c = client_factory(daily_budget_usd=0.0)
    r = c.post("/api/screen", json={"query": "screen ibuprofen"}, headers=KEY)
    assert r.status_code == 503
    assert r.json()["errors"][0]["error_class"] == "budget_exceeded"


def test_cors_allows_only_the_configured_origin(client_factory):
    c = client_factory()
    ok = c.options(
        "/api/screen",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-api-key,content-type",
        },
    )
    assert ok.headers.get("access-control-allow-origin") == "https://app.example.com"
    bad = c.options(
        "/api/screen",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in bad.headers


# ---- single-service mode: the API also serves the built frontend ----------------------------


@pytest.fixture
def static_client(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html>SPA</html>")
    (tmp_path / "assets" / "app-abc123.js").write_text("console.log(1)")
    (tmp_path / "favicon.txt").write_text("fav")
    (tmp_path.parent / "secret.txt").write_text("TOP-SECRET")
    c = TestClient(create_app(settings(static_dir=str(tmp_path)), llm()))
    c.__enter__()
    yield c
    c.__exit__(None, None, None)


def test_static_serves_index_assets_and_spa_fallback(static_client):
    assert "SPA" in static_client.get("/").text
    assert "SPA" in static_client.get("/audit/some/deep/link").text  # client-side route
    js = static_client.get("/assets/app-abc123.js")
    assert js.text == "console.log(1)" and "immutable" in js.headers["cache-control"]
    assert static_client.get("/").headers["cache-control"] == "no-cache"
    assert static_client.get("/favicon.txt").text == "fav"


def test_static_does_not_shadow_the_api(static_client):
    assert static_client.get("/api/health").json() == {"status": "ok"}
    assert static_client.head("/api/health").status_code == 200  # uptime monitors may use HEAD
    r = static_client.get("/api/does-not-exist")
    assert r.status_code == 404 and "SPA" not in r.text
    assert static_client.post("/api/auth/check", headers=KEY).json() == {"ok": True}


@pytest.mark.parametrize(
    "path", ["../secret.txt", "..%2fsecret.txt", "%2e%2e/secret.txt", "assets/../../secret.txt"]
)
def test_static_blocks_path_traversal(static_client, path):
    r = static_client.get(f"/{path}")
    assert "TOP-SECRET" not in r.text


def test_missing_build_fails_fast(tmp_path):
    with pytest.raises(RuntimeError, match="index.html"):
        create_app(settings(static_dir=str(tmp_path)), llm())
