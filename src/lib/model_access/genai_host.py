"""Server-to-server client for genai-host, the Bun service that serves the completion gateway, the engine and the tool server.

- The only module that knows genai-host (D6): its URL, its shared bearer token and its HTTP plumbing (`send_request`, `_request`)
- Provides `send_request`: one authenticated request to any route, which `lib.threads.engine` reuses for the engine's routes
  and `lib.assistant.chat_tools` for the chat's tools
- Consumes the token file genai-host creates on start
- Provides `request_headers` for every HTTP request to genai-host, also made elsewhere: the bearer token and the current
  trace in `X-Trace-Id` (contract perf-records)
- Provides the gateway URL and tokens
- Provides `put_secret_value`: a thread's secret answered by value goes to genai-host's tool server, which holds it in
  memory (contract gigachad-tool-server); the value travels only in the request body, which nothing here logs
- Provides `renew_login`: Pi renews one of its logins ahead of time, for the exchange between hosts (`lib.machine_sync.login_sync`)
- Provides the sign-in calls (`list_logins`, `start_login_flow`, `login_flow`, `answer_login_flow`, `cancel_login_flow`,
  `sign_out`): genai-host's `/logins` routes (contract sign-in). An answered value travels only in the request body
- Provides the store's calls (`library_items`, `library_item`, `install_library_item`, `add_library_connector`,
  `remove_library_item`): genai-host's `/library/*` routes (contract library-http); installing downloads, so they wait
  longer than other calls
- Provides `running_terminal`: the tmux server and session a thread's `terminal` tool processes run in, which only genai-host knows
- Provides the Memory window's calls (`memory_tree`, `memory_topic`, `memory_edit`): genai-host's `/memory/*` routes on
  memory-store's user memory plugin (contract user-memory-wiring); a refusal keeps genai-host's `{code, message}` body
- Provides `ask_cheap_model`: one question to the cheap tier's model, through genai-host's `/cheap/answers`
- Provides the zettelkasten's calls (`zettelkasten_*`): genai-host's `/zettelkasten/*` routes on the user's folder of notes
- Provides the Findings panel's reads and writes: genai-host's `/explorations` routes on memory-store's explorations
  (contract findings-panel)
- Provides `open_browser_stream`: genai-host's `/browser/stream` socket of a thread's browser (contract session-browser),
  opened with the full token; the backend relays it and never reaches an agent-browser port
- Answers are validated against the contract models below, a changed shape fails loudly with the field name
- Failures are `GenaiHostUnavailable` (503), `GenaiHostBadResponse` (502) or `GenaiHostRejected` (genai-host's own status and body)
- The disk scan for where a session may start is not genai-host's: it lives in `repository_index`
"""

from collections.abc import Mapping
from datetime import timedelta
import logging
import os
from pathlib import Path
import time
from typing import Annotated, Literal
from urllib.parse import quote, urlencode

import httpx
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from config import state_dir
from lib.foundation import perf
from lib.foundation.addresses import address
from lib.foundation.upstream import (
    TIMEOUT_SECONDS,
    UpstreamClient,
    UpstreamContractError,
    UpstreamRequestFailed,
    UpstreamUnavailable,
    error_message,
    upstream_url,
    validate_answer,
)

DEFAULT_URL = address("development", "genaiHost").url
# A genai-host answer slower than this is logged, so a stall names its call.
SLOW_SECONDS = 5.0
# Above the 90 s after which genai-host ends a download of the store itself.
LIBRARY_TIMEOUT_SECONDS = 120.0

logger = logging.getLogger(__name__)
LABEL = "genai-host"

# Failures before the request left: there was no connection to send it on.
_UNSENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
# Tests swap in an `httpx.MockTransport`, None is the real network.
_transport: httpx.AsyncBaseTransport | None = None
# Pooled connections of every HTTP call, closed with the app's lifespan (`upstream.close_clients`).
_client = UpstreamClient(env="GIGACHAD_GENAI_HOST_URL", default=DEFAULT_URL, label=LABEL)
# The token by file and modification time: re-read only when the file changed.
_token_cache: tuple[Path, int, str] | None = None


class GenaiHostUnavailable(UpstreamUnavailable):
    """genai-host does not answer, or its token file is missing (it never started)."""


class GenaiHostUnreached(GenaiHostUnavailable):
    """The request never got to genai-host, so it had no effect there."""


class GenaiHostBadResponse(UpstreamContractError):
    """genai-host answered with a shape this adapter does not know, the message names the field."""


class GenaiHostRejected(UpstreamRequestFailed):
    """genai-host refused the request: `status` and `body` (its JSON, else its text) are its own."""

    def __init__(self, status: int, message: str, body: object) -> None:
        super().__init__(status, message)
        self.body = body


class ContractModel(BaseModel):
    """genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes)."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore", frozen=True)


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


class RunningTerminal(ContractModel):
    """The tmux server (its socket) and session that hold a thread's running processes."""

    socket_path: str
    session: str


class RunningTerminalAnswer(ContractModel):
    terminal: RunningTerminal | None


class PreviewModels(ContractModel):
    """What a preview's model calls run on, as gateway ids: `model`, and the `picked` ones where they are asked for."""

    model: str
    picked: list[str]


def base_url() -> str:
    """Base URL the backend reaches genai-host at (`GIGACHAD_GENAI_HOST_URL`)."""
    return upstream_url("GIGACHAD_GENAI_HOST_URL", DEFAULT_URL)


def gateway_url() -> str:
    """Base URL of genai-host's OpenAI-compatible completion gateway."""
    return f"{base_url()}/v1"


def _token_file() -> Path:
    if override := os.environ.get("GENAI_HOST_TOKEN_FILE"):
        return Path(override)
    return state_dir() / "genai-host.token"


def token() -> str:
    """The shared bearer token genai-host wrote on first start, `GenaiHostUnavailable` when there is none."""
    global _token_cache
    path = _token_file()
    try:
        modified_ns = path.stat().st_mtime_ns
        if _token_cache is not None and _token_cache[:2] == (path, modified_ns):
            return _token_cache[2]
        value = path.read_text().strip()
    except OSError as exc:
        raise GenaiHostUnreached(f"{LABEL} token {path} is unreadable, is genai-host running? ({exc})") from exc
    if not value:
        raise GenaiHostUnreached(f"{LABEL} token {path} is empty")
    _token_cache = (path, modified_ns, value)
    return value


def gateway_token() -> str:
    """The gateway-only token (`/v1/*`) genai-host wrote on first start, for sandboxed callers. `GenaiHostUnavailable` when absent."""
    path = Path(os.environ.get("PI_GATEWAY_TOKEN_FILE") or state_dir() / "pi-gateway.token")
    try:
        value = path.read_text().strip()
    except OSError as exc:
        raise GenaiHostUnavailable(f"{LABEL} gateway token {path} is unreadable, is genai-host running? ({exc})") from exc
    if not value:
        raise GenaiHostUnavailable(f"{LABEL} gateway token {path} is empty")
    return value


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {token()}"}


def trace_headers() -> dict[str, str]:
    """The header that hands genai-host the current trace, none outside an action."""
    trace = perf.current_trace()
    return {} if trace is None else {"X-Trace-Id": trace}


def request_headers() -> dict[str, str]:
    """The headers of one HTTP request to genai-host."""
    return _auth_headers() | trace_headers()


def _body(response: httpx.Response) -> object:
    try:
        return response.json()
    except ValueError:
        return response.text


async def send_request(
    method: str,
    path: str,
    *,
    json: object = None,
    params: Mapping[str, str | int | list[str]] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> httpx.Response:
    """One authenticated request, `GenaiHostRejected` for an error status. A failure and a slow answer are logged with
    the call, its duration and the exception type."""
    headers = {**(headers or {}), **request_headers()}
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
        failure = GenaiHostUnreached if isinstance(exc, _UNSENT_ERRORS) else GenaiHostUnavailable
        raise failure(
            f"{LABEL} at {base_url()} does not answer {method} {path} after {elapsed:.0f} s ({kind}: {exc})"
        ) from exc
    elapsed = time.monotonic() - started
    if elapsed > SLOW_SECONDS:
        logger.warning("%s %s %s took %.1f s", LABEL, method, path, elapsed)
    if response.is_error:
        raise GenaiHostRejected(response.status_code, error_message(response), _body(response))
    return response


async def _request[Result](
    method: str,
    path: str,
    result: type[Result],
    *,
    json: object = None,
    params: Mapping[str, str | int | list[str]] | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> Result:
    response = await send_request(method, path, json=json, params=params, timeout=timeout)
    try:
        return validate_answer(result, response.content, label=LABEL, path=path)
    except UpstreamContractError as exc:
        raise GenaiHostBadResponse(str(exc)) from exc


async def put_secret_value(request_id: str, thread_id: str, value: str) -> None:
    """Hand genai-host the value answering the thread's secret request *request_id*."""
    await send_request("PUT", f"/tools/secret-values/{request_id}", json={"threadId": thread_id, "value": value})


async def renew_login(provider: str, min_validity: timedelta) -> None:
    """Have Pi renew its login for *provider* unless it stays valid for *min_validity*."""
    body = {"provider": provider, "minValidityMs": int(min_validity.total_seconds() * 1000)}
    await send_request("POST", "/logins/renew", json=body)


LoginMethod = Literal["key", "browser", "device_code"]


class LoginMethodChoice(ContractModel):
    method: LoginMethod
    label: str


class Login(ContractModel):
    id: str
    label: str
    state: Literal["signed_in", "signed_out", "expired"]
    methods: list[LoginMethodChoice]
    can_sign_out: bool
    note: str | None


class _Question(ContractModel):
    id: str
    message: str


class TypedQuestion(_Question):
    type: Literal["text", "secret", "pasted_address"]
    placeholder: str | None = None


class QuestionOption(ContractModel):
    id: str
    label: str
    description: str | None = None


class SelectQuestion(_Question):
    type: Literal["select"]
    options: list[QuestionOption]


class SignInPage(ContractModel):
    url: str
    message: str | None = None


class DeviceCode(ContractModel):
    code: str
    url: str
    expires_at: str | None = None


class SignInFlow(ContractModel):
    id: str
    login: str
    state: Literal["running", "done", "failed", "cancelled"]
    question: Annotated[TypedQuestion | SelectQuestion, Field(discriminator="type")] | None
    page: SignInPage | None
    device_code: DeviceCode | None
    progress: str | None
    error: str | None


def _flow_path(flow_id: str) -> str:
    return f"/logins/sign-in/{quote(flow_id, safe='')}"


async def list_logins(kind: str | None) -> list[Login]:
    """Everything that can be signed in to, of one *kind* or all."""
    params: dict[str, str | int] | None = None if kind is None else {"kind": kind}
    return await _request("GET", "/logins", list[Login], params=params)


async def start_login_flow(login: str, method: LoginMethod) -> SignInFlow:
    return await _request("POST", "/logins/sign-in", SignInFlow, json={"login": login, "method": method})


async def login_flow(flow_id: str) -> SignInFlow:
    return await _request("GET", _flow_path(flow_id), SignInFlow)


async def answer_login_flow(flow_id: str, question_id: str, value: str) -> SignInFlow:
    body = {"question": question_id, "value": value}
    return await _request("POST", f"{_flow_path(flow_id)}/answer", SignInFlow, json=body)


async def cancel_login_flow(flow_id: str) -> None:
    await send_request("DELETE", _flow_path(flow_id))


async def sign_out(login: str) -> None:
    await send_request("POST", "/logins/sign-out", json={"login": login})


StoreKind = Literal["agent", "skill", "connector"]


class StoreItem(ContractModel):
    kind: StoreKind
    catalogue: str
    entry: str
    name: str
    description: str
    source: str
    group: str | None
    url: str | None
    state: Literal["available", "installed", "update_available"]
    installed_id: str | None


class StoreBundleContents(ContractModel):
    skills: list[str]
    connectors: list[str]


class UnappliedField(ContractModel):
    field: str
    text: str


class StoreItemDetail(StoreItem):
    contains: StoreBundleContents
    unapplied: list[UnappliedField]
    connection: str | None
    logins: list[str]


class StoreItemPage(ContractModel):
    items: list[StoreItem]
    next_cursor: str | None
    notice: str | None


async def library_items(kind: str, source: str | None, query: str | None, cursor: str | None) -> StoreItemPage:
    """One page of the store's items of *kind*."""
    optional = {"source": source, "query": query, "cursor": cursor}
    params: dict[str, str | int] = {"kind": kind}
    params.update({name: value for name, value in optional.items() if value is not None})
    return await _request("GET", "/library/items", StoreItemPage, params=params, timeout=LIBRARY_TIMEOUT_SECONDS)


async def library_item(kind: str, catalogue: str, entry: str) -> StoreItemDetail:
    params: dict[str, str | int] = {"kind": kind, "catalogue": catalogue, "entry": entry}
    return await _request("GET", "/library/item", StoreItemDetail, params=params, timeout=LIBRARY_TIMEOUT_SECONDS)


async def install_library_item(kind: str, catalogue: str, entry: str) -> StoreItemDetail:
    body = {"kind": kind, "catalogue": catalogue, "entry": entry}
    return await _request("POST", "/library/install", StoreItemDetail, json=body, timeout=LIBRARY_TIMEOUT_SECONDS)


async def add_library_connector(url: str, name: str | None) -> StoreItemDetail:
    body = {"url": url} if name is None else {"url": url, "name": name}
    return await _request("POST", "/library/connectors", StoreItemDetail, json=body, timeout=LIBRARY_TIMEOUT_SECONDS)


async def remove_library_item(installed_id: str) -> None:
    path = f"/library/items/{quote(installed_id, safe='')}"
    await send_request("DELETE", path, timeout=LIBRARY_TIMEOUT_SECONDS)


async def running_terminal(thread_id: str) -> RunningTerminal | None:
    """Where the thread's running `terminal` processes can be attached to, None when none runs."""
    answer = await _request("GET", "/tools/running-terminal", RunningTerminalAnswer, params={"session": thread_id})
    return answer.terminal


async def preview_models() -> PreviewModels | None:
    """The models of this preview, None outside one."""
    try:
        return await _request("GET", "/preview/models", PreviewModels)
    except GenaiHostRejected as exc:
        if exc.status == httpx.codes.NOT_FOUND:
            return None
        raise


async def pick_preview_model(model: str) -> PreviewModels:
    """Let this preview's calls for the gateway id *model* run on it. Only for a pick of the user in a model menu."""
    return await _request("POST", "/preview/models", PreviewModels, json={"model": model})


async def memory_tree(path: str | None) -> list[TopicNode]:
    """The user memory's topics below *path*, the whole tree without it."""
    params: dict[str, str | int] | None = None if path is None else {"path": path}
    return await _request("GET", "/memory/tree", list[TopicNode], params=params)


async def memory_topic(path: str | None) -> Topic:
    """The user memory's topic *path* with its facts."""
    params: dict[str, str | int] | None = None if path is None else {"path": path}
    return await _request("GET", "/memory/topic", Topic, params=params)


async def memory_edit(edits: list[object]) -> EditResults:
    """Apply the Memory window's *edits* as the user; genai-host's plugin validates them."""
    return await _request("POST", "/memory/edit", EditResults, json={"edits": edits})


Level = Literal["high", "medium", "small"]
FindingImpact = Literal["critical", "high", "medium"]
ExplanationState = Literal["none", "waiting", "failed", "explained"]
PanelSection = Literal["medium", "closedByExplainer"]


# genai-host gives the model up after 30 s.
CHEAP_ANSWER_SECONDS = 35.0


class _CheapAnswer(ContractModel):
    text: str


async def ask_cheap_model(request: str) -> str:
    """The answer of the agent factory's cheap model to *request*: for small one-shot chores, no agent."""
    answer = await _request("POST", "/cheap/answers", _CheapAnswer, json={"request": request}, timeout=CHEAP_ANSWER_SECONDS)
    return answer.text


class ZettelkastenEntry(ContractModel):
    """A note of the zettelkasten as its list shows it.

    - `name` is its file name without `.md`, `folder` "" while it is unsorted
    - `links` are the names its text links to, existing notes or not; `created` is a date, "" when unknown
    - `length` counts the characters of its text without the header
    """

    name: str
    folder: str
    title: str
    summary: str
    tags: list[str]
    links: list[str]
    created: str
    is_unread: bool
    updated_at: str
    length: int


class ZettelkastenNote(ZettelkastenEntry):
    """A note with its text; `source` is the whole file, YAML header included."""

    body: str
    source: str


class ZettelkastenDone(ContractModel):
    ok: Literal[True]


async def zettelkasten_notes(query: str) -> list[ZettelkastenEntry]:
    """The notes that hold every word of *query*, all of them for an empty one."""
    return await _request("GET", "/zettelkasten/notes", list[ZettelkastenEntry], params={"query": query})


async def zettelkasten_note(name: str) -> ZettelkastenNote:
    """The note *name* with its text."""
    return await _request("GET", "/zettelkasten/note", ZettelkastenNote, params={"name": name})


async def zettelkasten_mark_read(name: str) -> ZettelkastenDone:
    """Note that the user opened the note *name*."""
    return await _request("POST", "/zettelkasten/read", ZettelkastenDone, json={"name": name})


async def zettelkasten_delete(name: str) -> ZettelkastenDone:
    """Delete the note *name* from disk."""
    return await _request("POST", "/zettelkasten/delete", ZettelkastenDone, json={"name": name})


async def zettelkasten_edit(name: str, source: str, replaced: str) -> ZettelkastenDone:
    """Replace the file of the note *name*; a 409 when it no longer is *replaced*."""
    return await _request("POST", "/zettelkasten/edit", ZettelkastenDone, json={"name": name, "source": source, "replaced": replaced})


async def zettelkasten_move(name: str, folder: str) -> ZettelkastenDone:
    """Move the note *name* into *folder*, "" for unsorted."""
    return await _request("POST", "/zettelkasten/move", ZettelkastenDone, json={"name": name, "folder": folder})


async def zettelkasten_folders() -> list[str]:
    """The names of all folders, the empty ones too."""
    return await _request("GET", "/zettelkasten/folders", list[str])


async def zettelkasten_create_folder(folder: str) -> ZettelkastenDone:
    """Create an empty folder."""
    return await _request("POST", "/zettelkasten/folders/create", ZettelkastenDone, json={"folder": folder})


async def zettelkasten_rename_folder(folder: str, to: str) -> ZettelkastenDone:
    """Rename *folder*; its notes keep their names."""
    return await _request("POST", "/zettelkasten/folders/rename", ZettelkastenDone, json={"folder": folder, "to": to})


async def zettelkasten_delete_folder(folder: str) -> ZettelkastenDone:
    """Delete an empty folder."""
    return await _request("POST", "/zettelkasten/folders/delete", ZettelkastenDone, json={"folder": folder})


class ZettelkastenImage(ContractModel):
    """An image stored for the notes; `reference` is the Markdown that shows it in any of them."""

    reference: str


class ZettelkastenImageData(ContractModel):
    """A PNG as base64."""

    data: str


async def zettelkasten_save_image(name: str, data: str) -> ZettelkastenImage:
    """Store the PNG *data* (base64) under the file name *name*."""
    return await _request("POST", "/zettelkasten/images", ZettelkastenImage, json={"name": name, "data": data})


async def zettelkasten_image(name: str) -> ZettelkastenImageData:
    """The stored image *name*."""
    return await _request("GET", "/zettelkasten/image", ZettelkastenImageData, params={"name": name})


def _is_absent(value: str | None) -> bool:
    return value is None


class FindingRef(ContractModel):
    """One finding: its id is only unique within its exploration (`<repository>/explorations/<name>`)."""

    exploration: str
    id: str


class Solution(ContractModel):
    title: str
    description: str
    effort: str


class Explanation(ContractModel):
    problem: str
    impact: str
    solutions: list[Solution]
    recommended: int
    recommendation: str


class FindingHead(FindingRef):
    number: str
    category: str
    impact: FindingImpact
    title: str
    place: str
    gain: Level | None
    complexity: Level | None
    sightings: int
    is_outdated: bool
    explanation_state: ExplanationState
    explanation: Explanation | None
    closed_reason: str


class FileEvidence(ContractModel):
    file: str
    line: int


class CommandEvidence(ContractModel):
    command: str
    input: str | None = Field(default=None, exclude_if=_is_absent)
    output: str | None = Field(default=None, exclude_if=_is_absent)


class FindingSighting(ContractModel):
    session: str
    chat: str
    task: str
    date: str


class FindingDetails(FindingRef):
    number: str
    category: str
    impact: FindingImpact
    title: str
    problem: str
    evidence: list[FileEvidence | CommandEvidence]
    gain: Level | None
    complexity: Level | None
    status_reason: str
    explanation_state: ExplanationState
    explanation: Explanation | None
    proposed_change: str
    expected_gain: str
    added_complexity: str
    session: str
    chat: str
    task: str
    wave: str
    plan: str
    sightings: list[FindingSighting]
    is_outdated: bool


class FindingDetailsList(ContractModel):
    findings: list[FindingDetails]


class FindingSection(ContractModel):
    """`refs` holds every finding of the section in order; `findings` is None for a collapsed one nobody asked for."""

    refs: list[FindingRef]
    findings: list[FindingHead] | None


class CategoryNumbers(ContractModel):
    category: str
    reported: int
    fixed: int
    dismissed: int
    not_real: int
    open: int


class FindingsPanel(ContractModel):
    scope: Literal["own", "repository"]
    important: FindingSection
    medium: FindingSection
    closed_by_explainer: FindingSection
    explorations: list[str]
    exploration: str | None
    explored: FindingSection
    categories: list[CategoryNumbers]
    is_clean_up_running: bool


class Acknowledged(ContractModel):
    """genai-host's `{}` answer to a write."""


async def findings_panel(
    repository: str,
    directory: Path,
    sessions: list[str] | None,
    exploration: str | None,
    open_sections: list[PanelSection] | None,
) -> FindingsPanel:
    """The Findings panel of *repository*, whose primary checkout is *directory*."""
    params: dict[str, str | int | list[str]] = {
        "repository": repository,
        "directory": str(directory),
        "session": sessions or [],
        "open": list(open_sections or []),
    }
    if exploration is not None:
        params["exploration"] = exploration
    return await _request("GET", "/explorations/panel", FindingsPanel, params=params)


def _refs_json(findings: list[FindingRef]) -> list[dict[str, str]]:
    return [{"exploration": ref.exploration, "id": ref.id} for ref in findings]


async def finding_details(directory: Path, findings: list[FindingRef]) -> FindingDetailsList:
    """The details of *findings* in the order asked."""
    body = {"directory": str(directory), "findings": _refs_json(findings)}
    return await _request("POST", "/explorations/details", FindingDetailsList, json=body)


async def dismiss_findings(findings: list[FindingRef], reason: str) -> Acknowledged:
    body = {"findings": _refs_json(findings), "reason": reason}
    return await _request("POST", "/explorations/dismiss", Acknowledged, json=body)


async def reopen_findings(findings: list[FindingRef]) -> Acknowledged:
    return await _request("POST", "/explorations/reopen", Acknowledged, json={"findings": _refs_json(findings)})


async def start_findings_clean_up(repository: str, directory: Path) -> Acknowledged:
    body = {"repository": repository, "directory": str(directory)}
    return await _request("POST", "/explorations/clean-up", Acknowledged, json=body)


async def open_browser_stream(thread_id: str) -> ClientConnection:
    """genai-host's stream socket of the thread's browser (`/browser/stream`), `GenaiHostUnavailable` when it cannot be opened."""
    url = "ws" + base_url().removeprefix("http") + "/browser/stream?" + urlencode({"session": thread_id})
    try:
        return await connect(url, additional_headers=_auth_headers(), max_size=None, compression=None, proxy=None)
    except (OSError, WebSocketException, TimeoutError) as exc:
        raise GenaiHostUnavailable(f"{LABEL} browser stream at {url} refused: {exc}") from exc
