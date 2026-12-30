# Strycast + llama-swap adapter

This example runs the `llm-http-server` dashboard (`/`) and chat (`/chat`) in front of an
existing Strycast / Gufo stack managed by
[llama-swap](https://github.com/mostlygeek/llama-swap).

It is a fork addition by `brunobarbosaux-ai`; the `llm_http_server` package itself is
unchanged from upstream `mavizao/llm-http-server` and remains Apache-2.0.

## What the adapter does

- `LlamaSwapEngine` implements the `llm_http_server.contract.Engine` interface:
  - proxies `/v1/chat/completions` streaming to llama-swap (`STRYCAST_LLAMA_SWAP`,
    default `http://127.0.0.1:8005`);
  - maps `reasoning_content`, `content`, tool calls, `usage`, `timings` and Gufo
    metrics (`x_strycast.metrics`) to `llm-http-server` events, so the dashboard shows
    prefill/decode tok/s, TTFT, MTP acceptance and request history;
  - counts tokens through Gufo `/tokenize` (`STRYCAST_GUFO`, default
    `http://127.0.0.1:11284`) with an estimate fallback;
  - reports live state from llama-swap `/running` and `/v1/models`, selecting only
    chat/text models (sidecar TTS/ASR/image workers are ignored), and from Gufo
    `/slots` and `/metrics`: live prefill/decode telemetry, prefix-cache reuse and
    the resident Gufo PID. An active Gufo slot is published even when the request
    came from another client (llama-swap `:8005` or Strycast `:11284`), so the
    dashboard live charts cover production traffic that bypasses the UI. Gufo's
    `prompt_ms`/`predicted_ms` rates fill prefill and decode phases shorter than
    the 1 s live-throughput sampling tick.
  - fills the dashboard cards from Gufo: **Resident weights** shows the active model
    and the Gufo host PID found via `/proc/*/cmdline` (`verified via process`);
    **Prefix cache (KV)** shows the last request's reused/prompt tokens (from Gufo
    `/slots`, falling back to the UI request row) and the cumulative
    `gufo_prefix_cache_hits_total` / `gufo_prefix_cache_queries_total` token ratio
    since Gufo started. Gufo exposes no Radix-node or per-slot stored-position
    counters, so those upstream fields are not reported.
- `LlamaSwapSwitch` implements the model-switch controller:
  - exposes only chat/text models from llama-swap's `/v1/models` catalog (image,
    audio, video, embedding and reranker models are hidden);
  - switches through `GET /upstream/<model>/` and waits for `/running` to report the
    target model as `ready`, reporting progress through `installing_target` and
    `starting_target` phases;
  - refuses switches while a request is running or queued (409).

## Run

Install the package from this fork into a virtual environment and run the example:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ./llm-http-server

# one-time token (chmod 600)
mkdir -p data
openssl rand -hex 24 > data/token.txt
chmod 600 data/token.txt

.venv/bin/python llm-http-server/examples/strycast/strycast_ui.py \
  --port 11290 \
  --host 0.0.0.0 \
  --allow-external \
  --allowed-hosts 10.10.1.201,localhost,127.0.0.1 \
  --token-file data/token.txt \
  --password-file data/password.json \
  --metrics-db data/metrics.sqlite
```

Open `http://<host>:11290/` for the dashboard or `/chat` for the chat. `/health` is public.

## Sign in

The server always keeps the access token (`data/token.txt`); it is the API key for scripts
(`Authorization: Bearer …`) and the master credential of the account. On top of it you can set a
human password. **Signing in with the token always ends with a password being set** — that is the
recovery path for a forgotten password:

- **First visit** (no password yet): the login page asks for the token. After signing in, the
  dashboard opens a dialog that **must** be completed — set a password (at least 8 characters,
  letters, digits and symbols such as `. , / & ^ % $`) and the dashboard loads. It cannot be
  dismissed until then.
- **With a password already set:** the login page asks for the password. Signing in with the
  password opens the dashboard normally; the header has a *Change password* button (it asks for the
  current password).
- **Forgotten password:** use the *use access token instead* link and sign in with the token. The
  dashboard opens the same mandatory dialog, and the new password **replaces the old one without
  asking for it** — the token is the proof. This is the only way to reset a forgotten password.
- A session opened with the token is *gated*: until a password is set, the server refuses its other
  API calls (`428`), so the gate cannot be skipped. Sessions opened with the password, and API
  clients that send the token header directly, are never gated.
- The password is stored hashed (PBKDF2-HMAC-SHA256) in `data/password.json` (chmod 600); the file
  is created when you first set it. Sign-in attempts are rate-limited per client address.
- Sessions last 12 hours and are kept in `data/sessions.sqlite`, so a service restart does not sign
  you out. Sessions opened before the gate existed keep working un-gated.

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `STRYCAST_LLAMA_SWAP` | `http://127.0.0.1:8005` | llama-swap base URL |
| `STRYCAST_GUFO` | `http://127.0.0.1:11284` | Gufo / Strycast engine base URL (tokenization) |
| `STRYCAST_METRICS_DB` | `strycast-ui-metrics.sqlite` | default value of `--metrics-db` |
| `STRYCAST_UI_TOKEN` / `STRYCAST_API_TOKEN` / `HTTP_SERVE_API_TOKEN` | — | token read from environment when `--token-file` is not used |

## Systemd user unit

Copy [`strycast-ui.service`](strycast-ui.service) to
`~/.config/systemd/user/strycast-ui.service`, adjust paths if your checkout lives
elsewhere, then:

```bash
systemctl --user daemon-reload
systemctl --user enable --now strycast-ui.service
```

Logs: `journalctl --user -u strycast-ui -f`.

## Network notes

- Bind to loopback only (omit `--allow-external`/`--host`) and use an SSH tunnel if
  you do not need LAN access. Otherwise keep `--token-file` and restrict
  `--allowed-hosts` to the addresses clients use.
- Traffic is plain HTTP; put a TLS reverse proxy in front on untrusted networks.
- If a firewall (UFW, etc.) is enabled on the host, allow TCP `11290` for LAN clients.

## Attribution

Upstream: <https://github.com/mavizao/llm-http-server> (Apache-2.0).
This example only adds an engine adapter and deployment notes; see the top-level
`README.md` and `LICENSE` of the fork.
