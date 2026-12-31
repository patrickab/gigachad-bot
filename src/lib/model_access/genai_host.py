"""Client for genai-host, the local service for models, agent threads, agent tools and stored knowledge.

Calls raise `GenaiHostUnavailable` without an answer, `GenaiHostRejected` for a refusal and `GenaiHostBadResponse` for an
answer of an unknown shape.
"""

from collections.abc import Mapping
from datetime import timedelta
import logging
import os
from pathlib import Path
import time
from urllib.parse import quote, urlencode

import httpx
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
from lib.model_access.generated_models import (
    Acknowledged,
    CheapAnswer,
    EditResults,
    FindingDetailsList,
    FindingRef,
    FindingsPanel,
    Login,
    LoginMethod,
    PanelSection,
    PreviewModels,
    RunningTerminal,
    RunningTerminalAnswer,
    SignInFlow,
    StoreItemDetail,
    StoreItemPage,
    SubagentReport,
    SubagentRow,
    Topic,
    TopicNode,
    ZettelkastenDone,
    ZettelkastenEntry,
    ZettelkastenImage,
    ZettelkastenImageData,
    ZettelkastenNote,
)

DEFAULT_URL = address("development", "genaiHost").url
SLOW_SECONDS = 5.0
# Above the 90 s after which genai-host ends a download of the store itself.
LIBRARY_TIMEOUT_SECONDS = 120.0

logger = logging.getLogger(__name__)
LABEL = "genai-host"

_UNSENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
# Tests swap in an `httpx.MockTransport`, None is the real network.
_transport: httpx.AsyncBaseTransport | None = None
_client = UpstreamClient(env="GIGACHAD_GENAI_HOST_URL", default=DEFAULT_URL, label=LABEL)
# The token's file, the file's modification time in nanoseconds, the token.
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


def base_url() -> str:
    return upstream_url("GIGACHAD_GENAI_HOST_URL", DEFAULT_URL)


def gateway_url() -> str:
    """Base URL of genai-host's OpenAI-compatible completion gateway."""
    return f"{base_url()}/v1"


def _token_file() -> Path:
    if override := os.environ.get("GENAI_HOST_TOKEN_FILE"):
        return Path(override)
    return state_dir() / "genai-host.token"


def token() -> str:
    """The bearer token for all of genai-host, `GenaiHostUnavailable` when it never started."""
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


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {token()}"}


def trace_headers() -> dict[str, str]:
    """The header that hands genai-host the current trace, none outside an action."""
    trace = perf.current_trace()
    return {} if trace is None else {"X-Trace-Id": trace}


def request_headers() -> dict[str, str]:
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
    """One authenticated request to any route. Failures and slow answers are logged."""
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
    """Hand genai-host the value answering the thread's secret request *request_id*. It is never logged."""
    await send_request("PUT", f"/tools/secret-values/{request_id}", json={"threadId": thread_id, "value": value})


async def renew_login(provider: str, min_validity: timedelta) -> None:
    """Have Pi renew its login for *provider* unless it stays valid for *min_validity*."""
    body = {"provider": provider, "minValidityMs": int(min_validity.total_seconds() * 1000)}
    await send_request("POST", "/logins/renew", json=body)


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


async def subagents(thread_id: str) -> list[SubagentRow]:
    """The subagents the thread started, oldest first, ended ones included."""
    return await _request("GET", "/tools/subagents", list[SubagentRow], params={"session": thread_id})


async def subagent_report(thread_id: str, subagent_id: str) -> SubagentReport:
    """The whole report of the thread's subagent; rejected with 404 when it has none."""
    params: dict[str, str | int] = {"session": thread_id, "id": subagent_id}
    return await _request("GET", "/tools/subagents/report", SubagentReport, params=params)


async def preview_models() -> PreviewModels | None:
    """The models of this preview, None outside one."""
    try:
        return await _request("GET", "/preview/models", PreviewModels)
    except GenaiHostRejected as exc:
        if exc.status == httpx.codes.NOT_FOUND:
            return None
        raise


async def pick_preview_model(model: str) -> PreviewModels:
    """Let this preview's calls for the gateway id *model* run on it, which the user picked in a model menu."""
    return await _request("POST", "/preview/models", PreviewModels, json={"model": model})


async def memory_tree(path: str | None) -> list[TopicNode]:
    """The user memory's topics below *path*, the whole tree without it."""
    params: dict[str, str | int] | None = None if path is None else {"path": path}
    return await _request("GET", "/memory/tree", list[TopicNode], params=params)


async def memory_topic(path: str | None) -> Topic:
    params: dict[str, str | int] | None = None if path is None else {"path": path}
    return await _request("GET", "/memory/topic", Topic, params=params)


async def memory_edit(edits: list[object]) -> EditResults:
    """Apply *edits* as the user; a bad edit is answered in its result."""
    return await _request("POST", "/memory/edit", EditResults, json={"edits": edits})


# genai-host gives the model up after 30 s.
CHEAP_ANSWER_SECONDS = 35.0


async def ask_cheap_model(request: str, contract: str) -> CheapAnswer:
    """What the agent factory's cheap model hands over for *request*, for small chores that need no agent.

    `text` is JSON in the shape of the agents' contract named *contract*, not checked yet.
    """
    body = {"request": request, "contract": contract}
    return await _request("POST", "/cheap/answers", CheapAnswer, json=body, timeout=CHEAP_ANSWER_SECONDS)


async def zettelkasten_notes(query: str) -> list[ZettelkastenEntry]:
    """The notes that match every regular expression in *query*, all of them for an empty one."""
    return await _request("GET", "/zettelkasten/notes", list[ZettelkastenEntry], params={"query": query})


async def zettelkasten_note(name: str) -> ZettelkastenNote:
    return await _request("GET", "/zettelkasten/note", ZettelkastenNote, params={"name": name})


async def zettelkasten_mark_read(name: str) -> ZettelkastenDone:
    return await _request("POST", "/zettelkasten/read", ZettelkastenDone, json={"name": name})


async def zettelkasten_delete(name: str) -> ZettelkastenDone:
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
    return await _request("POST", "/zettelkasten/folders/create", ZettelkastenDone, json={"folder": folder})


async def zettelkasten_rename_folder(folder: str, to: str) -> ZettelkastenDone:
    """Rename *folder*; its notes keep their names."""
    return await _request("POST", "/zettelkasten/folders/rename", ZettelkastenDone, json={"folder": folder, "to": to})


async def zettelkasten_delete_folder(folder: str) -> ZettelkastenDone:
    """Delete an empty folder."""
    return await _request("POST", "/zettelkasten/folders/delete", ZettelkastenDone, json={"folder": folder})


async def zettelkasten_save_image(name: str, data: str) -> ZettelkastenImage:
    """Store the PNG *data* (base64) under the file name *name*."""
    return await _request("POST", "/zettelkasten/images", ZettelkastenImage, json={"name": name, "data": data})


async def zettelkasten_image(name: str) -> ZettelkastenImageData:
    return await _request("GET", "/zettelkasten/image", ZettelkastenImageData, params={"name": name})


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
    """A socket that streams the thread's browser."""
    url = "ws" + base_url().removeprefix("http") + "/browser/stream?" + urlencode({"session": thread_id})
    try:
        return await connect(url, additional_headers=_auth_headers(), max_size=None, compression=None, proxy=None)
    except (OSError, WebSocketException, TimeoutError) as exc:
        raise GenaiHostUnavailable(f"{LABEL} browser stream at {url} refused: {exc}") from exc
