"""Tests of the human password: validation, the hashed store, the sign-in rate limiter and the session routes.

@package tests.test_password
"""

from __future__ import annotations

import json
import sqlite3
import time

import pytest

from llm_http_server.core.security import (LOGIN_MAX_FAILURES, LoginRateLimiter, PasswordStore, Policy, Sessions,
                                           validate_password)
from support import FakeEngine, FakeRegistry, http_request, running_server


def test_validate_password_accepts_the_allowed_characters() -> None:
    """Letters, digits and the symbols of the example are enough; eight characters pass."""
    assert validate_password("correct-horse") is None
    assert validate_password("a.b/c,d&e^f%g") is None
    assert validate_password("Passw0rd! with spaces") is None


def test_validate_password_refuses_short_and_control_characters() -> None:
    """Fewer than eight characters, or a control character, are refused."""
    assert validate_password("short") is not None
    assert validate_password("") is not None
    assert validate_password("        ") is not None
    assert validate_password("has\nnewline") is not None


def test_password_store_sets_verifies_and_never_stores_the_password(tmp_path) -> None:
    """The file holds a salted hash, `is_set` follows it and a wrong password does not match."""
    path = tmp_path / "password.json"
    store = PasswordStore(str(path))
    assert store.is_set() is False
    assert store.verify("anything") is False
    store.set("my-secret-pass")
    assert store.is_set() is True
    assert store.verify("my-secret-pass") is True
    assert store.verify("wrong") is False
    assert "my-secret-pass" not in path.read_text(encoding="utf-8")


def test_password_store_without_a_path_refuses_to_write(tmp_path) -> None:
    """With no file configured the store stays empty and `set` raises."""
    store = PasswordStore(None)
    assert store.is_set() is False
    assert store.verify("x") is False
    with pytest.raises(ValueError):
        store.set("whatever")


def test_password_store_ignores_surrounding_whitespace(tmp_path) -> None:
    """Setting and verifying strip the ends, so the same password matches with or without them."""
    store = PasswordStore(str(tmp_path / "p.json"))
    store.set("  spaced-pass  ")
    assert store.verify("spaced-pass") is True
    assert store.verify("  spaced-pass  ") is True


def test_password_store_reads_a_broken_file_as_empty(tmp_path) -> None:
    """A file that is not a usable record does not crash `is_set` or `verify`."""
    path = tmp_path / "password.json"
    path.write_text("not json", encoding="utf-8")
    store = PasswordStore(str(path))
    assert store.is_set() is False
    assert store.verify("x") is False


def test_rate_limiter_blocks_after_the_maximum_failures() -> None:
    """After `LOGIN_MAX_FAILURES` wrong answers the address waits; a success clears the counter."""
    limiter = LoginRateLimiter()
    address = "10.0.0.1"
    assert limiter.blocked(address) is False
    for _ in range(LOGIN_MAX_FAILURES):
        limiter.record_failure(address)
    assert limiter.blocked(address) is True
    limiter.reset(address)
    assert limiter.blocked(address) is False


def test_rate_limiter_ignores_a_missing_address() -> None:
    """Without an address there is nothing to block or count."""
    limiter = LoginRateLimiter()
    limiter.record_failure(None)
    assert limiter.blocked(None) is False


def test_sessions_survive_a_restart_with_a_database(tmp_path) -> None:
    """A session opened on one register is valid on the next one over the same file, until it is closed."""
    database = str(tmp_path / "sessions.sqlite")
    first = Sessions("test", 8080, database)
    identifier = first.open().split("=", 1)[1].split(";")[0]
    header = f"test_session_8080={identifier}"
    assert first.valid_one(header) is True
    second = Sessions("test", 8080, database)
    assert second.valid_one(header) is True
    second.close(header)
    assert Sessions("test", 8080, database).valid_one(header) is False


def test_sessions_are_memory_only_without_a_database() -> None:
    """With no database the sessions still work inside one register."""
    sessions = Sessions("test", 8080, None)
    identifier = sessions.open().split("=", 1)[1].split(";")[0]
    assert sessions.valid_one(f"test_session_8080={identifier}") is True


def test_token_session_is_gated_until_a_password_is_set() -> None:
    """A session opened with the token is gated; setting a password lifts the gate, a password session never is."""
    sessions = Sessions("test", 8080, None)
    token_header = f"test_session_8080={sessions.open(is_token=True).split('=', 1)[1].split(';')[0]}"
    password_header = f"test_session_8080={sessions.open().split('=', 1)[1].split(';')[0]}"
    assert sessions.is_gated(token_header) is True
    assert sessions.is_gated(password_header) is False
    sessions.mark_password_set(token_header)
    assert sessions.is_gated(token_header) is False
    assert sessions.is_gated(None) is False


def test_gate_survives_a_restart_with_a_database(tmp_path) -> None:
    """The gate of a token session and the fact it was lifted are kept in the database."""
    database = str(tmp_path / "sessions.sqlite")
    first = Sessions("test", 8080, database)
    header = f"test_session_8080={first.open(is_token=True).split('=', 1)[1].split(';')[0]}"
    assert Sessions("test", 8080, database).is_gated(header) is True
    first.mark_password_set(header)
    assert Sessions("test", 8080, database).is_gated(header) is False


def test_an_older_sessions_file_is_migrated(tmp_path) -> None:
    """A database written before the gate columns still opens, with its sessions un-gated."""
    database = str(tmp_path / "sessions.sqlite")
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE browser_sessions (id TEXT PRIMARY KEY, expires_at REAL NOT NULL)")
    connection.execute("INSERT INTO browser_sessions (id, expires_at) VALUES ('old-id', ?)", (time.time() + 3600,))
    connection.commit()
    connection.close()
    sessions = Sessions("test", 8080, database)
    header = "test_session_8080=old-id"
    assert sessions.valid_one(header) is True
    assert sessions.is_gated(header) is False


@pytest.fixture
def password_server(tmp_path):
    """Server with a password file and no token, on loopback."""
    password_file = str(tmp_path / "password.json")
    engine, registry = FakeEngine(), FakeRegistry()
    with running_server(engine, registry, password_file=password_file) as server:
        yield server, password_file


def test_password_status_set_and_sign_in(password_server) -> None:
    """The status route follows the password, the session route opens a cookie with it and refuses a wrong one."""
    server, _ = password_server
    status, _, body = http_request(server, "GET", "/api/password/status")
    assert status == 200 and json.loads(body) == {"set": False, "available": True, "gated": False}
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "first-password", "confirm": "first-password"},
                                headers={"X-Local-Request": "1"})
    assert status == 204
    status, _, body = http_request(server, "GET", "/api/password/status")
    assert json.loads(body) == {"set": True, "available": True, "gated": False}
    status, headers, _ = http_request(server, "POST", "/api/session", {"password": "first-password"})
    assert status == 204 and "set-cookie" in headers
    status, _, _ = http_request(server, "POST", "/api/session", {"password": "not-it"})
    assert status == 401


def test_password_status_reports_unavailable_without_a_file() -> None:
    """A server started without a password file says the feature is off and refuses to set one."""
    engine, registry = FakeEngine(), FakeRegistry()
    with running_server(engine, registry) as server:  # no password_file
        status, _, body = http_request(server, "GET", "/api/password/status")
        assert status == 200 and json.loads(body) == {"set": False, "available": False, "gated": False}
        status, _, _ = http_request(server, "POST", "/api/password",
                                    {"password": "first-password", "confirm": "first-password"},
                                    headers={"X-Local-Request": "1"})
        assert status == 503


def test_set_password_validates_the_body_and_the_local_header(password_server) -> None:
    """A mismatched confirmation, a short password or a missing local header are refused."""
    server, _ = password_server
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "first-password", "confirm": "different"},
                                headers={"X-Local-Request": "1"})
    assert status == 400
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "short", "confirm": "short"},
                                headers={"X-Local-Request": "1"})
    assert status == 400
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "first-password", "confirm": "first-password"})
    assert status == 403


def test_changing_a_password_asks_for_the_current_one(password_server) -> None:
    """Once a password exists, changing it needs the current one."""
    server, _ = password_server
    http_request(server, "POST", "/api/password", {"password": "first-password", "confirm": "first-password"},
                 headers={"X-Local-Request": "1"})
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "second-password", "confirm": "second-password"},
                                headers={"X-Local-Request": "1"})
    assert status == 403
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "second-password", "confirm": "second-password",
                                 "current_password": "first-password"},
                                headers={"X-Local-Request": "1"})
    assert status == 204
    status, _, _ = http_request(server, "POST", "/api/session", {"password": "second-password"})
    assert status == 204


TOKEN = "test-token"


@pytest.fixture
def token_server(tmp_path):
    """Server with a token and a password file, on loopback."""
    password_file = str(tmp_path / "password.json")
    policy = Policy.create("127.0.0.1", token=TOKEN)
    engine, registry = FakeEngine(), FakeRegistry()
    with running_server(engine, registry, policy=policy, password_file=password_file) as server:
        yield server, password_file


def _login(server, body: dict) -> dict:
    """Sign in and return the `Cookie` header of the new session."""
    status, headers, _ = http_request(server, "POST", "/api/session", body)
    assert status == 204
    return {"Cookie": headers["set-cookie"].split(";")[0]}


def test_token_login_is_gated_until_a_password_is_set(token_server) -> None:
    """A token login is gated: other API routes answer 428 until a password is set, which lifts the gate."""
    server, _ = token_server
    cookie = _login(server, {"token": TOKEN})
    status, _, body = http_request(server, "GET", "/api/password/status", headers=cookie)
    assert status == 200 and json.loads(body)["gated"] is True
    status, _, _ = http_request(server, "GET", "/api/state", headers=cookie)
    assert status == 428
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "recovered-pass", "confirm": "recovered-pass"},
                                headers={**cookie, "X-Local-Request": "1"})
    assert status == 204
    status, _, body = http_request(server, "GET", "/api/password/status", headers=cookie)
    assert status == 200 and json.loads(body)["gated"] is False
    status, _, _ = http_request(server, "GET", "/api/state", headers=cookie)
    assert status == 200


def test_gated_token_session_overrides_an_existing_password(token_server) -> None:
    """A gated token session sets a new password without proving the old one; a password session must prove it."""
    server, _ = token_server
    cookie = _login(server, {"token": TOKEN})
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "first-password", "confirm": "first-password"},
                                headers={**cookie, "X-Local-Request": "1"})
    assert status == 204
    # A fresh token login is gated again and overrides the password without the current one.
    cookie2 = _login(server, {"token": TOKEN})
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "second-password", "confirm": "second-password"},
                                headers={**cookie2, "X-Local-Request": "1"})
    assert status == 204
    # A password login is not gated and must prove the current password to change it.
    cookie3 = _login(server, {"password": "second-password"})
    status, _, body = http_request(server, "GET", "/api/password/status", headers=cookie3)
    assert status == 200 and json.loads(body)["gated"] is False
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "third-password", "confirm": "third-password"},
                                headers={**cookie3, "X-Local-Request": "1"})
    assert status == 403
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "third-password", "confirm": "third-password",
                                 "current_password": "second-password"},
                                headers={**cookie3, "X-Local-Request": "1"})
    assert status == 204


def test_token_header_requests_are_not_gated(token_server) -> None:
    """An API client that sends the token itself is never gated, even while a password exists."""
    server, _ = token_server
    auth = {"Authorization": f"Bearer {TOKEN}"}
    status, _, _ = http_request(server, "GET", "/api/state", headers=auth)
    assert status == 200
