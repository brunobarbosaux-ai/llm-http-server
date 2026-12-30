"""Exposure policy: who may reach the server and how a request proves it.

Responsibilities:
- Refuse to listen outside loopback unless the operator asked for it, named the accepted hosts and set a token.
- Check the `Host` header (DNS rebinding) and the `Origin` header (cross-site requests) of every request.
- Authenticate `/v1/*` and `/api/*` by `Authorization: Bearer`, `X-API-Key` or a browser session cookie.
- Keep the browser sessions opened with the token.
- Keep an optional human password (PBKDF2) that opens the same browser sessions, and rate-limit the sign-in route.

@package llm_http_server.core.security
@llmdoc Fail-closed: the policy is validated before the socket is opened, so a refused configuration never listens.
        Traffic is plain HTTP; on a network that is not trusted, put a TLS proxy in front.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import sqlite3
import threading
import time
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit

HOSTS_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
WILDCARD_ADDRESSES = frozenset({"0.0.0.0", "::", ""})
MUTATING_METHODS = frozenset({"POST", "PUT", "DELETE"})
SESSION_ROUTE = "/api/session"
SESSION_END_ROUTE = "/api/session/logout"
SESSION_LIFETIME_S = 12 * 3600.0
MAX_SESSIONS = 1000
PASSWORD_ROUTE = "/api/password"
PASSWORD_STATUS_ROUTE = "/api/password/status"
PASSWORD_MIN_LENGTH = 8
PASSWORD_ITERATIONS = 600_000
PASSWORD_SALT_BYTES = 16
LOGIN_MAX_FAILURES = 10
LOGIN_LOCKOUT_S = 60.0


class PolicyError(ValueError):
    """The exposure configuration is refused. The message tells the operator which option is missing."""


def normalize_host(value: str | None) -> str:
    """Extract the lower-case host of a `Host` header or listen address.

    @param value For example `203.0.113.10:8080` or `[::1]:8080`.
    @return Host without port and brackets, or an empty string when absent or malformed.
    """
    if not isinstance(value, str):
        return ""
    text = value.strip().lower()
    if not text or any(c in text for c in (" ", "\t", "\r", "\n", "/", "@", "\\")):
        return ""
    if text.startswith("["):
        closing = text.find("]")
        if closing < 0:
            return ""
        rest = text[closing + 1:]
        if rest and (not rest.startswith(":") or not rest[1:].isdecimal()):
            return ""
        return text[1:closing]
    if text.count(":") > 1:  # IPv6 without brackets, as in a listen address
        return text
    if ":" in text:
        host, port = text.rsplit(":", 1)
        return host if port.isdecimal() else ""
    return text


def wildcard_address(address: str) -> bool:
    """Say whether a listen address means every interface, however it is written (`0`, `::0`, a host name).

    @param address Listen address, without a port.
    @return True when any address it resolves to is unspecified; False when it does not resolve, since listening
            fails too.
    """
    try:
        found_values = {item[4][0] for item in socket.getaddrinfo(address.strip("[]"), None, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError):
        return False
    for text in found_values:
        ip = ipaddress.ip_address(text.split("%", 1)[0])
        if ip.is_unspecified or (getattr(ip, "ipv4_mapped", None) or ip).is_unspecified:
            return True
    return False


def normalize_origin(origin: str | None) -> str:
    """Normalize a `scheme://host[:port]` origin for exact comparison.

    @param origin `Origin` header or entry of `--allowed-origins`.
    @return Canonical origin without the default port, or an empty string when invalid.
    """
    if not isinstance(origin, str):
        return ""
    try:
        parts = urlsplit(origin.strip().rstrip("/"))
        port = parts.port
    except ValueError:
        return ""
    schema, host = parts.scheme.lower(), (parts.hostname or "").lower()
    if schema not in ("http", "https") or not host or parts.path or parts.query or parts.fragment:
        return ""
    host = f"[{host}]" if ":" in host else host
    if port is None or (schema, port) in (("http", 80), ("https", 443)):
        return f"{schema}://{host}"
    return f"{schema}://{host}:{port}"


def text_list(items: Iterable[str] | str | None) -> list[str]:
    """Read a comma separated text or an iterable of texts.

    @param items Value of the option.
    @return Non empty items, trimmed.
    """
    if items is None:
        return []
    parts = items.split(",") if isinstance(items, str) else list(items)
    return [part.strip() for part in parts if part.strip()]


def load_token(file: str | os.PathLike[str] | None, variables: Iterable[str]) -> str | None:
    """Load the API token.

    @param file Token file (`--token-file`), or None.
    @param variables Environment variables read, in order, when there is no file.
    @return Token, or None when none is configured.
    @throws PolicyError Unreadable or empty token file.
    """
    if file is not None:
        try:
            content = Path(file).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as error:
            raise PolicyError(f"cannot read the token file {file}: {error}") from error
        if not content:
            raise PolicyError(f"empty token file: {file}")
        return content
    for name in variables:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


@dataclass(frozen=True)
class Policy:
    """Validated exposure policy of one server.

    @llmdoc Build it with `create`, which applies the rules. `origins` is None when the operator listed none: then an
            external server accepts the origins whose host is in `hosts`.
    """

    external: bool
    hosts: frozenset[str]
    origins: frozenset[str] | None
    token: str | None

    @classmethod
    def create(cls, address: str, allow_external: bool = False, hosts: Iterable[str] | str | None = None,
               origins: Iterable[str] | str | None = None, token: str | None = None, allow_no_token: bool = False,
               token_variables: Iterable[str] = ()) -> "Policy":
        """Validate the options and build the policy.

        @param address Listen address.
        @param allow_external `--allow-external`.
        @param hosts `--allowed-hosts`.
        @param origins `--allowed-origins`.
        @param token API token, or None.
        @param allow_no_token `--allow-no-token`.
        @param token_variables Token environment variables, only for the message.
        @return Policy ready to use.
        @throws PolicyError Invalid entry, or an address outside loopback without `--allow-external`, without a token
                or, on a wildcard address, without `--allowed-hosts`.
        """
        given = text_list(hosts)
        invalid_values = [item for item in given if not normalize_host(item)]
        if invalid_values:
            raise PolicyError(f"invalid entry in --allowed-hosts: {', '.join(invalid_values)}")
        normalized_hosts = frozenset(normalize_host(item) for item in given)
        normalized_origins = None
        if origins is not None:
            raw_ones = text_list(origins)
            invalid_ones = [item for item in raw_ones if not normalize_origin(item)]
            if invalid_ones:
                raise PolicyError(f"invalid entry in --allowed-origins: {', '.join(invalid_ones)}")
            normalized_origins = frozenset(normalize_origin(item) for item in raw_ones)
        host = normalize_host(address)
        if host in HOSTS_LOOPBACK:
            return cls(False, normalized_hosts | HOSTS_LOOPBACK, normalized_origins, token)
        if not allow_external:
            raise PolicyError(f"refusing to listen on {address!r}: addresses outside loopback need --allow-external, "
                              "--allowed-hosts and a token")
        if not normalized_hosts and (host in WILDCARD_ADDRESSES or wildcard_address(address)):
            raise PolicyError(f"refusing to listen on {address!r}: a wildcard address needs --allowed-hosts with the "
                              "names or addresses clients use, for example "
                              "--allowed-hosts localhost,127.0.0.1,192.168.0.10")
        if not token and not allow_no_token:
            names = " or ".join(token_variables)
            raise PolicyError(f"refusing to listen on {address!r}: addresses outside loopback need a token; use "
                              f"--token-file{' or set ' + names if names else ''}. --allow-no-token skips this check "
                              "on a host isolated by a firewall")
        return cls(True, normalized_hosts or HOSTS_LOOPBACK | {host}, normalized_origins, token)

    def host_allowed(self, header: str | None) -> bool:
        """Check a `Host` header.

        @param header Raw value.
        @return True when the host is in the list.
        """
        return normalize_host(header) in self.hosts

    def origin_allowed(self, origin: str | None) -> bool:
        """Check an `Origin` header.

        @param origin Raw value.
        @return True for a listed origin. On loopback, any loopback origin is also accepted; on an external server
                without a list, any origin whose host is accepted.
        """
        normal = normalize_origin(origin)
        if not normal:
            return False
        if self.origins is not None and normal in self.origins:
            return True
        host = (urlsplit(normal).hostname or "").lower()
        if not self.external:
            return host in HOSTS_LOOPBACK
        return self.origins is None and host in self.hosts

    def requires_token(self, path: str) -> bool:
        """Say whether a path needs authentication.

        @param path Path of the request.
        @return True for `/v1/*` and `/api/*`, except the login route, when there is a token.
        """
        return bool(self.token) and path != SESSION_ROUTE and path.startswith(("/v1/", "/api/"))

    def token_matches(self, candidate: str | None) -> bool:
        """Compare a token in constant time.

        @param candidate Token sent by the client.
        @return True when it is the configured token.
        """
        if not self.token or not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self.token.encode("utf-8"))

    def headers_match(self, authorization: str | None, key: str | None) -> bool:
        """Check `Authorization: Bearer` and `X-API-Key`.

        @param authorization `Authorization` header.
        @param key `X-API-Key` header.
        @return True when either carries the token.
        """
        bearer = None
        if authorization and authorization.strip().lower().startswith("bearer "):
            bearer = authorization.strip()[7:].strip()
        return self.token_matches(bearer) or self.token_matches((key or "").strip())


class Sessions:
    """Browser sessions opened with the token or the password.

    @llmdoc The cookie carries a random identifier, never the credential. When a database path is given the sessions are
            kept in SQLite and survive a restart; otherwise they live in memory only and a restart asks to sign in again.
            The cookie name has the port because browsers share cookies between ports of the same host.
    """

    def __init__(self, prefix: str, port: int, database: str | None = None) -> None:
        """Create the register, loading the sessions the database still holds.

        @param prefix Brand prefix of the cookie name.
        @param port Port of the server.
        @param database SQLite file that keeps the sessions across restarts, or None for memory only.
        """
        self.cookie_name = f"{prefix}_session_{port}"
        self._lock = threading.Lock()
        # id -> (expires_at, opened_with_token, cleared); `cleared` lifts the gate of a token session.
        self._sessions: dict[str, tuple[float, bool, bool]] = {}
        self._connection: sqlite3.Connection | None = None
        if database:
            try:
                self._connection = sqlite3.connect(database, check_same_thread=False, isolation_level=None)
                self._connection.execute("PRAGMA journal_mode=WAL")
                self._connection.execute(
                    "CREATE TABLE IF NOT EXISTS browser_sessions (id TEXT PRIMARY KEY, expires_at REAL NOT NULL)")
                self._migrate()
                now = time.time()
                for identifier, expires_at, opened_with, cleared in self._connection.execute(
                        "SELECT id, expires_at, opened_with, cleared FROM browser_sessions WHERE expires_at > ?",
                        (now,)):
                    self._sessions[identifier] = (expires_at, opened_with == "token", bool(cleared))
                self._connection.execute("DELETE FROM browser_sessions WHERE expires_at <= ?", (now,))
            except sqlite3.Error:
                self._connection = None  # a broken sessions file must not stop the server: fall back to memory

    def _migrate(self) -> None:
        """Add the columns of the token gate to an older sessions file. The caller holds no lock yet."""
        columns = {row[1] for row in self._connection.execute("PRAGMA table_info(browser_sessions)")}
        if "opened_with" not in columns:
            self._connection.execute(
                "ALTER TABLE browser_sessions ADD COLUMN opened_with TEXT NOT NULL DEFAULT 'password'")
        if "cleared" not in columns:
            self._connection.execute("ALTER TABLE browser_sessions ADD COLUMN cleared INTEGER NOT NULL DEFAULT 0")

    def open(self, is_token: bool = False) -> str:
        """Open a session.

        @param is_token True when the session was opened with the access token, which gates it until a password is set.
        @return Value of the `Set-Cookie` header.
        """
        identifier = secrets.token_urlsafe(32)
        expires_at = time.time() + SESSION_LIFETIME_S
        with self._lock:
            self._sweep()
            while len(self._sessions) >= MAX_SESSIONS:
                del self._sessions[next(iter(self._sessions))]
            self._sessions[identifier] = (expires_at, is_token, False)
            self._write("INSERT OR REPLACE INTO browser_sessions (id, expires_at, opened_with, cleared) "
                        "VALUES (?, ?, ?, ?)",
                        (identifier, expires_at, "token" if is_token else "password", 0))
        return (f"{self.cookie_name}={identifier}; Path=/; Max-Age={int(SESSION_LIFETIME_S)}; HttpOnly; "
                "SameSite=Strict")

    def _sweep(self) -> None:
        """Drop the expired sessions of memory and of the database. The caller holds the lock."""
        now = time.time()
        self._sessions = {i: rec for i, rec in self._sessions.items() if rec[0] > now}
        self._write("DELETE FROM browser_sessions WHERE expires_at <= ?", (now,))

    def _write(self, sql: str, parameters: tuple) -> None:
        """Run a statement against the sessions database, if there is one. The caller holds the lock."""
        if self._connection is None:
            return
        try:
            self._connection.execute(sql, parameters)
        except sqlite3.Error:
            pass

    def _new_id(self, header: str | None) -> str | None:
        """Read the session identifier from a `Cookie` header.

        @param header Raw value.
        @return Identifier, or None.
        """
        if not header:
            return None
        try:
            item = SimpleCookie(header).get(self.cookie_name)
        except CookieError:
            return None
        return item.value if item is not None else None

    def valid_one(self, header: str | None) -> bool:
        """Check the session of a request.

        @param header `Cookie` header.
        @return True for an open session that has not expired.
        """
        identifier = self._new_id(header)
        if identifier is None:
            return False
        with self._lock:
            record = self._sessions.get(identifier)
            return record is not None and record[0] > time.time()

    def is_gated(self, header: str | None) -> bool:
        """Say whether the session of a request must set a password before its other actions.

        @param header `Cookie` header.
        @return True for an open session opened with the token that has not set a password yet.
        @llmdoc This is the gate of the token login: the session works for the password routes only until
                `mark_password_set` lifts it.
        """
        identifier = self._new_id(header)
        if identifier is None:
            return False
        with self._lock:
            record = self._sessions.get(identifier)
            return record is not None and record[0] > time.time() and record[1] and not record[2]

    def mark_password_set(self, header: str | None) -> None:
        """Lift the gate of the session of a request once it set a password.

        @param header `Cookie` header.
        """
        identifier = self._new_id(header)
        if identifier is None:
            return
        with self._lock:
            record = self._sessions.get(identifier)
            if record is not None:
                self._sessions[identifier] = (record[0], record[1], True)
                self._write("UPDATE browser_sessions SET cleared = 1 WHERE id = ?", (identifier,))

    def close(self, header: str | None) -> str:
        """Close the session of a request.

        @param header `Cookie` header.
        @return Value of the `Set-Cookie` header that removes the cookie.
        """
        identifier = self._new_id(header)
        with self._lock:
            self._sessions.pop(identifier or "", None)
            if identifier:
                self._write("DELETE FROM browser_sessions WHERE id = ?", (identifier,))
        return f"{self.cookie_name}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"


def validate_password(password: str) -> str | None:
    """Check a password and return the reason it is refused, or None when it is accepted.

    @param password Candidate password.
    @return English reason, or None.
    @llmdoc At least `PASSWORD_MIN_LENGTH` characters of printable ASCII (letters, digits and symbols such as
            `. , / & ^ % $`). Leading and trailing whitespace is not part of the password.
    """
    value = password.strip()
    if len(value) < PASSWORD_MIN_LENGTH:
        return f"the password needs at least {PASSWORD_MIN_LENGTH} characters"
    if any(not (32 <= ord(character) <= 126) for character in value):
        return "the password can only use printable characters (letters, digits and symbols)"
    return None


class PasswordStore:
    """The single human password, kept hashed in a JSON file.

    @llmdoc PBKDF2-HMAC-SHA256 with a random salt; the file never holds the password. Thread-safe: the sign-in route and
            the dashboard can read and change it from different threads.
    """

    def __init__(self, path: str | None) -> None:
        """Prepare the store.

        @param path JSON file that holds the hashed password, or None to disable the password.
        """
        self._path = path
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        """Say whether a password file is configured for this store.

        @return True when the store has a path to read and write, so a password can be set.
        """
        return bool(self._path)

    def is_set(self) -> bool:
        """Say whether a password exists.

        @return True when the file holds a usable hash.
        """
        return self._read() is not None

    def _read(self) -> dict | None:
        """Read the stored record, or None when there is no usable one. The caller holds the lock."""
        if not self._path:
            return None
        try:
            with open(self._path, encoding="utf-8") as file:
                record = json.load(file)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict):
            return None
        if not all(isinstance(record.get(key), str) for key in ("salt", "hash")):
            return None
        iterations = record.get("iterations")
        if not isinstance(iterations, int) or iterations <= 0:
            return None
        return record

    def verify(self, password: str) -> bool:
        """Check a password against the stored hash.

        @param password Candidate password.
        @return True when it matches.
        """
        with self._lock:
            record = self._read()
        if record is None:
            return False
        candidate = self._hash(password, bytes.fromhex(record["salt"]), int(record["iterations"]))
        return hmac.compare_digest(candidate, bytes.fromhex(record["hash"]))

    def set(self, password: str) -> None:
        """Hash a password and write it to the file.

        @param password New password.
        @throws ValueError The path is missing or the file cannot be written.
        """
        if not self._path:
            raise ValueError("no password file configured")
        salt = secrets.token_bytes(PASSWORD_SALT_BYTES)
        digest = self._hash(password, salt, PASSWORD_ITERATIONS)
        record = {"salt": salt.hex(), "hash": digest.hex(), "iterations": PASSWORD_ITERATIONS,
                  "updated": time.time()}
        directory = os.path.dirname(os.path.abspath(self._path))
        os.makedirs(directory, exist_ok=True)
        temporary = f"{self._path}.tmp"
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(record, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, self._path)
        try:
            os.chmod(self._path, 0o600)
        except OSError:
            pass

    @staticmethod
    def _hash(password: str, salt: bytes, iterations: int) -> bytes:
        """Derive the key of a password.

        @param password Password, stripped of surrounding whitespace.
        @param salt Random salt.
        @param iterations PBKDF2 rounds.
        @return Raw key.
        """
        return hashlib.pbkdf2_hmac("sha256", password.strip().encode("utf-8"), salt, iterations)


class LoginRateLimiter:
    """Limits the sign-in attempts per client address.

    @llmdoc In memory: after `LOGIN_MAX_FAILURES` wrong answers the address waits `LOGIN_LOCKOUT_S` seconds. A success
            clears the counter. It slows a guesser down; the PBKDF2 cost is what really protects the password.
    """

    def __init__(self) -> None:
        """Create an empty limiter."""
        self._lock = threading.Lock()
        self._failures: dict[str, tuple[int, float]] = {}

    def blocked(self, address: str | None) -> bool:
        """Say whether the address must wait before trying again.

        @param address Client address, or None.
        @return True while the address is locked out.
        """
        if not address:
            return False
        with self._lock:
            failures, until = self._failures.get(address, (0, 0.0))
            return failures >= LOGIN_MAX_FAILURES and time.monotonic() < until

    def record_failure(self, address: str | None) -> None:
        """Count a wrong answer.

        @param address Client address, or None.
        """
        if not address:
            return
        with self._lock:
            failures, _ = self._failures.get(address, (0, 0.0))
            self._failures[address] = (failures + 1, time.monotonic() + LOGIN_LOCKOUT_S)

    def reset(self, address: str | None) -> None:
        """Clear the counter after a success.

        @param address Client address, or None.
        """
        if not address:
            return
        with self._lock:
            self._failures.pop(address, None)
