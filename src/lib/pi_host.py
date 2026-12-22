"""Server-to-server client for pi-host, the Bun service that serves the completion gateway, the engine and the tool server.

- The only module that knows pi-host (D6): its URL, its shared bearer token and its HTTP plumbing (`_send`, `_request`),
  which `lib.engine` reuses for the engine's routes
- Consumes the token file pi-host creates on start
- Provides the gateway URL and tokens
- Provides `put_secret_value`: a thread's secret answered by value goes to pi-host's tool server, which holds it in
  memory (contract gigachad-tool-server); the value travels only in the request body, which nothing here logs
- Provides the Memory window's calls (`memory_tree`, `memory_topic`, `memory_edit`): pi-host's `/memory/*` routes on
  memory-store's user memory plugin (contract user-memory-wiring); a refusal keeps pi-host's `{code, message}` body
- Provides `open_browser_stream`: pi-host's `/browser/stream` socket of a thread's browser (contract session-browser),
  opened with the full token; the backend relays it and never reaches an agent-browser port
- Answers are validated against the contract models below, a changed shape fails loudly with the field name
- Failures are `PiHostUnavailable` (503), `PiHostBadResponse` (502) or `PiHostRejected` (pi-host's own status and body)
- Also scans the disk for the repositories a session may start in (`scan_repositories`, stored by `repository_index`)
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
from typing import Literal
from urllib.parse import urlencode

import httpx
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from lib.upstream import (
    TIMEOUT_SECONDS,
    UpstreamClient,
    UpstreamContractError,
    UpstreamRequestFailed,
    UpstreamUnavailable,
    error_message,
    upstream_url,
    validate_answer,
)

DEFAULT_URL = "http://127.0.0.1:8300"
# pi-host gives each RPC to a Pi child 30 s (`REQUEST_TIMEOUT_MS`), a start runs several (`get_state`, `set_model`,
# `set_thinking_level`) and a prompt waits for the extension command it runs. Calls that wait on a child get more than
# that, so the backend never hangs up on a request pi-host is still allowed to finish. Reads keep `TIMEOUT_SECONDS`.
CHILD_TIMEOUT_SECONDS = 75.0
# A pi-host answer slower than this is logged, so a stall names its call.
SLOW_SECONDS = 5.0

logger = logging.getLogger(__name__)
LABEL = "pi-host"
REPOSITORIES_ROOT = Path.home() / "git"
HOME = Path.home()
DEV_ROOT = HOME / "dev"
SCAN_DEPTH = 4
SCAN_SKIP = frozenset({"node_modules", ".cache", ".local", ".cargo", ".rustup", ".npm", ".venv", "venv", ".git", "__pycache__"})

# Tests swap in an `httpx.MockTransport`, None is the real network.
_transport: httpx.AsyncBaseTransport | None = None
# Pooled connections of every HTTP call, closed with the app's lifespan (`upstream.close_clients`).
_client = UpstreamClient(env="GIGACHAD_PI_HOST_URL", default=DEFAULT_URL, label=LABEL)
# The token by file and modification time: re-read only when the file changed.
_token_cache: tuple[Path, int, str] | None = None


class PiHostUnavailable(UpstreamUnavailable):
    """pi-host does not answer, or its token file is missing (it never started)."""


class PiHostBadResponse(UpstreamContractError):
    """pi-host answered with a shape this adapter does not know, the message names the field."""


class PiHostRejected(UpstreamRequestFailed):
    """pi-host refused the request: `status` and `body` (its JSON, else its text) are its own."""

    def __init__(self, status: int, message: str, body: object) -> None:
        super().__init__(status, message)
        self.body = body


class ContractModel(BaseModel):
    """pi-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes)."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore", frozen=True)


class Health(ContractModel):
    ok: bool
    pi_version: str


class MemoryModel(ContractModel):
    """The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed.

    Fields the plugin adds later pass through to the browser unchanged.
    """

    model_config = ConfigDict(extra="allow")


class TopicNode(MemoryModel):
    path: str
    descriptor: str
    fact_count: int
    children: list["TopicNode"]


class TopicFact(MemoryModel):
    id: str
    text: str
    at: str
    by: str
    why: str


class Topic(MemoryModel):
    path: str
    descriptor: str
    facts: list[TopicFact]


class EditApplied(MemoryModel):
    ok: Literal[True]
    id: str | None = None


class EditFailed(MemoryModel):
    ok: Literal[False]
    code: str
    message: str


class EditResults(MemoryModel):
    results: list[EditApplied | EditFailed]


@dataclass(frozen=True)
class Repository:
    name: str
    path: str


def base_url() -> str:
    """Base URL the backend reaches pi-host at (`GIGACHAD_PI_HOST_URL`)."""
    return upstream_url("GIGACHAD_PI_HOST_URL", DEFAULT_URL)


def gateway_url() -> str:
    """Base URL of pi-host's OpenAI-compatible completion gateway."""
    return f"{base_url()}/v1"


def _token_file() -> Path:
    if override := os.environ.get("PI_HOST_TOKEN_FILE"):
        return Path(override)
    state_home = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state_home) / "gigachad-bot" / "pi-host.token"


def token() -> str:
    """The shared bearer token pi-host wrote on first start, `PiHostUnavailable` when there is none."""
    global _token_cache
    path = _token_file()
    try:
        modified_ns = path.stat().st_mtime_ns
        if _token_cache is not None and _token_cache[:2] == (path, modified_ns):
            return _token_cache[2]
        value = path.read_text().strip()
    except OSError as exc:
        raise PiHostUnavailable(f"{LABEL} token {path} is unreadable, is pi-host running? ({exc})") from exc
    if not value:
        raise PiHostUnavailable(f"{LABEL} token {path} is empty")
    _token_cache = (path, modified_ns, value)
    return value


def gateway_token() -> str:
    """The gateway-only token (`/v1/*`) pi-host wrote on first start, for sandboxed callers. `PiHostUnavailable` when absent."""
    state_home = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    path = Path(os.environ.get("PI_GATEWAY_TOKEN_FILE") or Path(state_home) / "gigachad-bot" / "pi-gateway.token")
    try:
        value = path.read_text().strip()
    except OSError as exc:
        raise PiHostUnavailable(f"{LABEL} gateway token {path} is unreadable, is pi-host running? ({exc})") from exc
    if not value:
        raise PiHostUnavailable(f"{LABEL} gateway token {path} is empty")
    return value


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {token()}"}


def _body(response: httpx.Response) -> object:
    try:
        return response.json()
    except ValueError:
        return response.text


async def _send(
    method: str,
    path: str,
    *,
    json: object = None,
    params: dict[str, str | int] | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> httpx.Response:
    """One authenticated request, `PiHostRejected` for an error status. A failure and a slow answer are logged with
    the call, its duration and the exception type."""
    headers = _auth_headers()
    started = time.monotonic()
    try:
        _client.transport = _transport
        response = await _client.http().request(
            method, f"{base_url()}{path}", json=json, params=params, headers=headers, timeout=timeout
        )
    except httpx.HTTPError as exc:
        elapsed = time.monotonic() - started
        kind = type(exc).__name__
        logger.warning("%s %s %s failed after %.1f s (limit %.0f s): %s %s", LABEL, method, path, elapsed, timeout, kind, exc)
        raise PiHostUnavailable(
            f"{LABEL} at {base_url()} does not answer {method} {path} after {elapsed:.0f} s ({kind}: {exc})"
        ) from exc
    elapsed = time.monotonic() - started
    if elapsed > SLOW_SECONDS:
        logger.warning("%s %s %s took %.1f s", LABEL, method, path, elapsed)
    if response.is_error:
        raise PiHostRejected(response.status_code, error_message(response), _body(response))
    return response


async def _request[Result](
    method: str,
    path: str,
    result: type[Result],
    *,
    json: object = None,
    params: dict[str, str | int] | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> Result:
    response = await _send(method, path, json=json, params=params, timeout=timeout)
    try:
        return validate_answer(result, response.content, label=LABEL, path=path)
    except UpstreamContractError as exc:
        raise PiHostBadResponse(str(exc)) from exc


async def put_secret_value(request_id: str, thread_id: str, value: str) -> None:
    """Hand pi-host the value answering the thread's secret request *request_id*."""
    await _send("PUT", f"/tools/secret-values/{request_id}", json={"threadId": thread_id, "value": value})


async def health() -> Health:
    return await _request("GET", "/health", Health)


async def memory_tree(path: str | None) -> list[TopicNode]:
    """The user memory's topics below *path*, the whole tree without it."""
    params: dict[str, str | int] | None = None if path is None else {"path": path}
    return await _request("GET", "/memory/tree", list[TopicNode], params=params)


async def memory_topic(path: str | None) -> Topic:
    """The user memory's topic *path* with its facts."""
    params: dict[str, str | int] | None = None if path is None else {"path": path}
    return await _request("GET", "/memory/topic", Topic, params=params)


async def memory_edit(edits: list[object]) -> EditResults:
    """Apply the Memory window's *edits* as the user; pi-host's plugin validates them."""
    return await _request("POST", "/memory/edit", EditResults, json={"edits": edits})


async def open_browser_stream(thread_id: str) -> ClientConnection:
    """pi-host's stream socket of the thread's browser (`/browser/stream`), `PiHostUnavailable` when it cannot be opened."""
    url = "ws" + base_url().removeprefix("http") + "/browser/stream?" + urlencode({"session": thread_id})
    try:
        return await connect(url, additional_headers=_auth_headers(), max_size=None, compression=None, proxy=None)
    except (OSError, WebSocketException, TimeoutError) as exc:
        raise PiHostUnavailable(f"{LABEL} browser stream at {url} refused: {exc}") from exc



def _is_folder(directory: Path) -> bool:
    return directory.is_dir() and not directory.name.startswith(".") and not directory.is_symlink()


def _git_repositories(directory: Path, depth: int) -> list[Path]:
    """Folders under *directory* holding a `.git`, not descending into a repository or `SCAN_SKIP`."""
    try:
        children = sorted(directory.iterdir(), key=lambda child: child.name.lower())
    except OSError:
        return []
    found: list[Path] = []
    for child in children:
        if child.name in SCAN_SKIP or child.is_symlink() or not child.is_dir():
            continue
        if (child / ".git").exists():
            found.append(child)
        elif depth > 1:
            found.extend(_git_repositories(child, depth - 1))
    return found


def repository_name(folder: Path) -> str:
    """The name `scan_repositories` gives *folder*: plain `<folder>` directly under `~/git` or `~/dev`, else
    `<path from ~>`, the absolute path outside `~`."""
    if folder.parent in (REPOSITORIES_ROOT, REPOSITORIES_ROOT.resolve(), DEV_ROOT, DEV_ROOT.resolve()):
        return folder.name
    return str(folder.relative_to(HOME)) if folder.is_relative_to(HOME) else str(folder)


def scan_repositories() -> list[Repository]:
    """Walk the disk for where a session may start, by name: every folder directly under `~/git`, every folder
    directly under `~/dev` and every Git checkout found within `SCAN_DEPTH` levels of `~` (names: `repository_name`).

    - Takes seconds on a full home folder: requests read the stored list (`repository_index`), never this
    """
    paths: dict[str, Path] = {}
    for parent in (REPOSITORIES_ROOT, DEV_ROOT):
        if parent.is_dir():
            for child in sorted(parent.iterdir(), key=lambda child: child.name.lower()):
                if _is_folder(child):
                    paths.setdefault(repository_name(child), child)
    for checkout in _git_repositories(HOME, SCAN_DEPTH):
        if checkout.parent not in (REPOSITORIES_ROOT, DEV_ROOT):  # those are listed above, unless hidden
            paths.setdefault(repository_name(checkout), checkout)
    return [Repository(name=name, path=str(path)) for name, path in paths.items()]
