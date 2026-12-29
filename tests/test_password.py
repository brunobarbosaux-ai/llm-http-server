"""Tests of the human password: validation, the hashed store, the sign-in rate limiter and the session routes.

@package tests.test_password
"""

from __future__ import annotations

import json

import pytest

from llm_http_server.core.security import (LOGIN_MAX_FAILURES, LoginRateLimiter, PasswordStore, Sessions,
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
    assert status == 200 and json.loads(body) == {"set": False, "available": True}
    status, _, _ = http_request(server, "POST", "/api/password",
                                {"password": "first-password", "confirm": "first-password"},
                                headers={"X-Local-Request": "1"})
    assert status == 204
    status, _, body = http_request(server, "GET", "/api/password/status")
    assert json.loads(body) == {"set": True, "available": True}
    status, headers, _ = http_request(server, "POST", "/api/session", {"password": "first-password"})
    assert status == 204 and "set-cookie" in headers
    status, _, _ = http_request(server, "POST", "/api/session", {"password": "not-it"})
    assert status == 401


def test_password_status_reports_unavailable_without_a_file() -> None:
    """A server started without a password file says the feature is off and refuses to set one."""
    engine, registry = FakeEngine(), FakeRegistry()
    with running_server(engine, registry) as server:  # no password_file
        status, _, body = http_request(server, "GET", "/api/password/status")
        assert status == 200 and json.loads(body) == {"set": False, "available": False}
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
