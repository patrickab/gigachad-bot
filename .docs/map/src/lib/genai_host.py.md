# `src/lib/genai_host.py`

The backend's client for genai-host, the companion service that runs model calls, agent threads and agent tools.

The address of that service, its access token, a shared request path with uniform errors and typed answers are kept here. The user memory window, the findings views, secret answers and the live browser view go through it directly; the agent engine's client builds on the same request functions. Chat completions, the model list, provider usage and the engine's event stream take only the address and token from here and open their own connections.

Consumes:
- The bearer token file genai-host writes on start (`GENAI_HOST_TOKEN_FILE`, else in the state directory)
- A separate gateway-only token file for sandboxed callers (`PI_GATEWAY_TOKEN_FILE`, else in the state directory)
- genai-host's `/tools/secret-values`, `/tools/running-terminal`, `/memory/*`, `/explorations/*` and `/browser/stream` routes
- `GIGACHAD_GENAI_HOST_URL`, by default `http://127.0.0.1:8300`

Provides:
- Authenticated requests whose answers are validated, so a changed shape fails naming the field
- Distinct failures: unavailable, bad response, and rejected with genai-host's own status and body
- A marker for requests that never left, which therefore had no effect on genai-host
- The base URL and token of the OpenAI-compatible completion gateway
- Where a thread's running terminal processes can be attached to, None when none runs
- The Findings panel's shapes and calls, which type the backend's API schema

Invariants:
- A secret value travels only in the request body and is never logged
- The full token stays in the backend; sandboxed callers get the gateway-only token

State:
- The full token cached by path and modification time, and one pooled HTTP client closed with the app

Facts:
- Connection failures and an unreadable or empty token file count as never sent; a read timeout may hide a request that took effect
- Answer models ignore unknown fields, except the memory models, which pass them on to the browser
- A command evidence's absent `input` or `output` is left out of the serialized JSON, not sent as null
- Calls slower than 5 seconds are logged with their route
- Tests replace the network by setting the module's transport variable

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/addresses.py`](addresses.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/terminal.py`](../backend/routes/terminal.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/thread_feed.py`](../backend/thread_feed.py.md)
- [`src/lib/claude_accounts.py`](claude_accounts.py.md)
- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/login_sync.py`](login_sync.py.md)
- [`src/lib/pi_models.py`](pi_models.py.md)
- [`src/lib/provider_usage.py`](provider_usage.py.md)
- [`src/lib/research.py`](research.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContractModel`](#interface-ContractModel) | class | ×4 | ×82 | genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/genai_host.py:88-91` |
| [`Acknowledged`](#interface-Acknowledged) | class | ×0 | ×0 | genai-host's `{}` answer to a write. | `src/lib/genai_host.py:434-435` |
| [`CategoryNumbers`](#interface-CategoryNumbers) | class | ×0 | ×0 |  | `src/lib/genai_host.py:413-419` |
| [`CommandEvidence`](#interface-CommandEvidence) | class | ×0 | ×0 |  | `src/lib/genai_host.py:365-368` |
| [`DEFAULT_URL`](#interface-DEFAULT_URL) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:51` |
| [`EditApplied`](#interface-EditApplied) | class | ×0 | ×0 |  | `src/lib/genai_host.py:124-126` |
| [`EditFailed`](#interface-EditFailed) | class | ×0 | ×0 |  | `src/lib/genai_host.py:129-132` |
| [`EditResults`](#interface-EditResults) | class | ×0 | ×0 |  | `src/lib/genai_host.py:135-136` |
| [`Explanation`](#interface-Explanation) | class | ×0 | ×0 |  | `src/lib/genai_host.py:337-342` |
| [`ExplanationState`](#interface-ExplanationState) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:316` |
| [`FileEvidence`](#interface-FileEvidence) | class | ×0 | ×0 |  | `src/lib/genai_host.py:360-362` |
| [`FindingDetails`](#interface-FindingDetails) | class | ×0 | ×0 |  | `src/lib/genai_host.py:378-399` |
| [`FindingDetailsList`](#interface-FindingDetailsList) | class | ×0 | ×0 |  | `src/lib/genai_host.py:402-403` |
| [`FindingHead`](#interface-FindingHead) | class | ×0 | ×0 |  | `src/lib/genai_host.py:345-357` |
| [`FindingImpact`](#interface-FindingImpact) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:315` |
| [`FindingRef`](#interface-FindingRef) | class | ×0 | ×0 | One finding: its id is only unique within its exploration (`&lt;repository>/explorations/&lt;name>`). | `src/lib/genai_host.py:324-328` |
| [`FindingSection`](#interface-FindingSection) | class | ×0 | ×0 | `refs` holds every finding of the section in order; `findings` is None for a collapsed one nobody asked for. | `src/lib/genai_host.py:406-410` |
| [`FindingSighting`](#interface-FindingSighting) | class | ×0 | ×0 |  | `src/lib/genai_host.py:371-375` |
| [`FindingsPanel`](#interface-FindingsPanel) | class | ×0 | ×0 |  | `src/lib/genai_host.py:422-431` |
| [`FinishedSignIn`](#interface-FinishedSignIn) | class | ×0 | ×0 |  | `src/lib/genai_host.py:274-275` |
| [`GenaiHostBadResponse`](#interface-GenaiHostBadResponse) | class | ×0 | ×0 | genai-host answered with a shape this adapter does not know, the message names the field. | `src/lib/genai_host.py:76-77` |
| [`GenaiHostRejected`](#interface-GenaiHostRejected) | class | ×0 | ×0 | genai-host refused the request: `status` and `body` (its JSON, else its text) are its own. | `src/lib/genai_host.py:80-85` |
| [`GenaiHostUnavailable`](#interface-GenaiHostUnavailable) | class | ×0 | ×0 | genai-host does not answer, or its token file is missing (it never started). | `src/lib/genai_host.py:68-69` |
| [`GenaiHostUnreached`](#interface-GenaiHostUnreached) | class | ×0 | ×0 | The request never got to genai-host, so it had no effect there. | `src/lib/genai_host.py:72-73` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:56` |
| [`Level`](#interface-Level) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:314` |
| [`MemoryModel`](#interface-MemoryModel) | class | ×0 | ×0 | The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed. | `src/lib/genai_host.py:94-100` |
| [`PanelSection`](#interface-PanelSection) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:317` |
| [`RunningTerminal`](#interface-RunningTerminal) | class | ×0 | ×0 | The tmux server (its socket) and session that hold a thread's running processes. | `src/lib/genai_host.py:139-143` |
| [`RunningTerminalAnswer`](#interface-RunningTerminalAnswer) | class | ×0 | ×0 |  | `src/lib/genai_host.py:146-147` |
| [`SLOW_SECONDS`](#interface-SLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:53` |
| [`Solution`](#interface-Solution) | class | ×0 | ×0 |  | `src/lib/genai_host.py:331-334` |
| [`StartedSignIn`](#interface-StartedSignIn) | class | ×0 | ×0 |  | `src/lib/genai_host.py:270-271` |
| [`Topic`](#interface-Topic) | class | ×0 | ×0 |  | `src/lib/genai_host.py:118-121` |
| [`TopicFact`](#interface-TopicFact) | class | ×0 | ×0 |  | `src/lib/genai_host.py:110-115` |
| [`TopicNode`](#interface-TopicNode) | class | ×0 | ×0 |  | `src/lib/genai_host.py:103-107` |
| [`base_url`](#interface-base_url) | function | ×0 | ×0 | Base URL the backend reaches genai-host at (`GIGACHAD_GENAI_HOST_URL`). | `src/lib/genai_host.py:150-152` |
| [`dismiss_findings`](#interface-dismiss_findings) | function | ×0 | ×0 |  | `src/lib/genai_host.py:467-469` |
| [`finding_details`](#interface-finding_details) | function | ×0 | ×0 | The details of *findings* in the order asked. | `src/lib/genai_host.py:461-464` |
| [`findings_panel`](#interface-findings_panel) | function | ×0 | ×0 | The Findings panel of *repository*, whose primary checkout is *directory*. | `src/lib/genai_host.py:438-454` |
| [`finish_claude_login`](#interface-finish_claude_login) | function | ×0 | ×0 | The login the started sign-in ends with. Secret. | `src/lib/genai_host.py:283-288` |
| [`gateway_token`](#interface-gateway_token) | function | ×0 | ×0 | The gateway-only token (`/v1/*`) genai-host wrote on first start, for sandboxed callers. `GenaiHostUnavailable` when… | `src/lib/genai_host.py:183-192` |
| [`gateway_url`](#interface-gateway_url) | function | ×0 | ×0 | Base URL of genai-host's OpenAI-compatible completion gateway. | `src/lib/genai_host.py:155-157` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:55` |
| [`memory_edit`](#interface-memory_edit) | function | ×0 | ×0 | Apply the Memory window's *edits* as the user; genai-host's plugin validates them. | `src/lib/genai_host.py:309-311` |
| [`memory_topic`](#interface-memory_topic) | function | ×0 | ×0 | The user memory's topic *path* with its facts. | `src/lib/genai_host.py:303-306` |
| [`memory_tree`](#interface-memory_tree) | function | ×0 | ×0 | The user memory's topics below *path*, the whole tree without it. | `src/lib/genai_host.py:297-300` |
| [`open_browser_stream`](#interface-open_browser_stream) | function | ×0 | ×0 | genai-host's stream socket of the thread's browser (`/browser/stream`), `GenaiHostUnavailable` when it cannot be opened. | `src/lib/genai_host.py:481-487` |
| [`put_secret_value`](#interface-put_secret_value) | function | ×0 | ×0 | Hand genai-host the value answering the thread's secret request *request_id*. | `src/lib/genai_host.py:255-257` |
| [`renew_login`](#interface-renew_login) | function | ×0 | ×0 | Have Pi renew its login for *provider* unless it stays valid for *min_validity*. | `src/lib/genai_host.py:260-263` |
| [`reopen_findings`](#interface-reopen_findings) | function | ×0 | ×0 |  | `src/lib/genai_host.py:472-473` |
| [`running_terminal`](#interface-running_terminal) | function | ×0 | ×0 | Where the thread's running `terminal` processes can be attached to, None when none runs. | `src/lib/genai_host.py:291-294` |
| [`start_claude_login`](#interface-start_claude_login) | function | ×0 | ×0 | The page that signs in to a Claude subscription and shows the code for `finish_claude_login`. | `src/lib/genai_host.py:278-280` |
| [`start_findings_clean_up`](#interface-start_findings_clean_up) | function | ×0 | ×0 |  | `src/lib/genai_host.py:476-478` |
| [`token`](#interface-token) | function | ×0 | ×0 | The shared bearer token genai-host wrote on first start, `GenaiHostUnavailable` when there is none. | `src/lib/genai_host.py:166-180` |

<a id="interface-ContractModel"></a>

**`ContractModel`** · `src/lib/genai_host.py:88-91` · class · ×4 files · ×82 uses

```python
class ContractModel(BaseModel)
```

genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

<a id="interface-Acknowledged"></a>

**`Acknowledged`** · `src/lib/genai_host.py:434-435` · class · ×0 files · ×0 uses

```python
class Acknowledged(ContractModel)
```

genai-host's `{}` answer to a write.

<a id="interface-CategoryNumbers"></a>

**`CategoryNumbers`** · `src/lib/genai_host.py:413-419` · class · ×0 files · ×0 uses

```python
class CategoryNumbers(ContractModel)
```

<a id="interface-CommandEvidence"></a>

**`CommandEvidence`** · `src/lib/genai_host.py:365-368` · class · ×0 files · ×0 uses

```python
class CommandEvidence(ContractModel)
```

<a id="interface-DEFAULT_URL"></a>

**`DEFAULT_URL`** · `src/lib/genai_host.py:51` · constant · ×0 files · ×0 uses

```python
DEFAULT_URL
```

<a id="interface-EditApplied"></a>

**`EditApplied`** · `src/lib/genai_host.py:124-126` · class · ×0 files · ×0 uses

```python
class EditApplied(MemoryModel)
```

<a id="interface-EditFailed"></a>

**`EditFailed`** · `src/lib/genai_host.py:129-132` · class · ×0 files · ×0 uses

```python
class EditFailed(MemoryModel)
```

<a id="interface-EditResults"></a>

**`EditResults`** · `src/lib/genai_host.py:135-136` · class · ×0 files · ×0 uses

```python
class EditResults(MemoryModel)
```

<a id="interface-Explanation"></a>

**`Explanation`** · `src/lib/genai_host.py:337-342` · class · ×0 files · ×0 uses

```python
class Explanation(ContractModel)
```

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `src/lib/genai_host.py:316` · constant · ×0 files · ×0 uses

```python
ExplanationState
```

<a id="interface-FileEvidence"></a>

**`FileEvidence`** · `src/lib/genai_host.py:360-362` · class · ×0 files · ×0 uses

```python
class FileEvidence(ContractModel)
```

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `src/lib/genai_host.py:378-399` · class · ×0 files · ×0 uses

```python
class FindingDetails(FindingRef)
```

<a id="interface-FindingDetailsList"></a>

**`FindingDetailsList`** · `src/lib/genai_host.py:402-403` · class · ×0 files · ×0 uses

```python
class FindingDetailsList(ContractModel)
```

<a id="interface-FindingHead"></a>

**`FindingHead`** · `src/lib/genai_host.py:345-357` · class · ×0 files · ×0 uses

```python
class FindingHead(FindingRef)
```

<a id="interface-FindingImpact"></a>

**`FindingImpact`** · `src/lib/genai_host.py:315` · constant · ×0 files · ×0 uses

```python
FindingImpact
```

<a id="interface-FindingRef"></a>

**`FindingRef`** · `src/lib/genai_host.py:324-328` · class · ×0 files · ×0 uses

```python
class FindingRef(ContractModel)
```

One finding: its id is only unique within its exploration (`<repository>/explorations/<name>`).

<a id="interface-FindingSection"></a>

**`FindingSection`** · `src/lib/genai_host.py:406-410` · class · ×0 files · ×0 uses

```python
class FindingSection(ContractModel)
```

`refs` holds every finding of the section in order; `findings` is None for a collapsed one nobody asked for.

<a id="interface-FindingSighting"></a>

**`FindingSighting`** · `src/lib/genai_host.py:371-375` · class · ×0 files · ×0 uses

```python
class FindingSighting(ContractModel)
```

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `src/lib/genai_host.py:422-431` · class · ×0 files · ×0 uses

```python
class FindingsPanel(ContractModel)
```

<a id="interface-FinishedSignIn"></a>

**`FinishedSignIn`** · `src/lib/genai_host.py:274-275` · class · ×0 files · ×0 uses

```python
class FinishedSignIn(ContractModel)
```

<a id="interface-GenaiHostBadResponse"></a>

**`GenaiHostBadResponse`** · `src/lib/genai_host.py:76-77` · class · ×0 files · ×0 uses

```python
class GenaiHostBadResponse(UpstreamContractError)
```

genai-host answered with a shape this adapter does not know, the message names the field.

<a id="interface-GenaiHostRejected"></a>

**`GenaiHostRejected`** · `src/lib/genai_host.py:80-85` · class · ×0 files · ×0 uses

```python
class GenaiHostRejected(UpstreamRequestFailed)
```

genai-host refused the request: `status` and `body` (its JSON, else its text) are its own.

<a id="interface-GenaiHostUnavailable"></a>

**`GenaiHostUnavailable`** · `src/lib/genai_host.py:68-69` · class · ×0 files · ×0 uses

```python
class GenaiHostUnavailable(UpstreamUnavailable)
```

genai-host does not answer, or its token file is missing (it never started).

<a id="interface-GenaiHostUnreached"></a>

**`GenaiHostUnreached`** · `src/lib/genai_host.py:72-73` · class · ×0 files · ×0 uses

```python
class GenaiHostUnreached(GenaiHostUnavailable)
```

The request never got to genai-host, so it had no effect there.

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/genai_host.py:56` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-Level"></a>

**`Level`** · `src/lib/genai_host.py:314` · constant · ×0 files · ×0 uses

```python
Level
```

<a id="interface-MemoryModel"></a>

**`MemoryModel`** · `src/lib/genai_host.py:94-100` · class · ×0 files · ×0 uses

```python
class MemoryModel(ContractModel)
```

The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed.

Fields the plugin adds later pass through to the browser unchanged.

<a id="interface-PanelSection"></a>

**`PanelSection`** · `src/lib/genai_host.py:317` · constant · ×0 files · ×0 uses

```python
PanelSection
```

<a id="interface-RunningTerminal"></a>

**`RunningTerminal`** · `src/lib/genai_host.py:139-143` · class · ×0 files · ×0 uses

```python
class RunningTerminal(ContractModel)
```

The tmux server (its socket) and session that hold a thread's running processes.

<a id="interface-RunningTerminalAnswer"></a>

**`RunningTerminalAnswer`** · `src/lib/genai_host.py:146-147` · class · ×0 files · ×0 uses

```python
class RunningTerminalAnswer(ContractModel)
```

<a id="interface-SLOW_SECONDS"></a>

**`SLOW_SECONDS`** · `src/lib/genai_host.py:53` · constant · ×0 files · ×0 uses

```python
SLOW_SECONDS
```

<a id="interface-Solution"></a>

**`Solution`** · `src/lib/genai_host.py:331-334` · class · ×0 files · ×0 uses

```python
class Solution(ContractModel)
```

<a id="interface-StartedSignIn"></a>

**`StartedSignIn`** · `src/lib/genai_host.py:270-271` · class · ×0 files · ×0 uses

```python
class StartedSignIn(ContractModel)
```

<a id="interface-Topic"></a>

**`Topic`** · `src/lib/genai_host.py:118-121` · class · ×0 files · ×0 uses

```python
class Topic(MemoryModel)
```

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/lib/genai_host.py:110-115` · class · ×0 files · ×0 uses

```python
class TopicFact(MemoryModel)
```

<a id="interface-TopicNode"></a>

**`TopicNode`** · `src/lib/genai_host.py:103-107` · class · ×0 files · ×0 uses

```python
class TopicNode(MemoryModel)
```

<a id="interface-base_url"></a>

**`base_url`** · `src/lib/genai_host.py:150-152` · function · ×0 files · ×0 uses

```python
def base_url() -> str
```

Base URL the backend reaches genai-host at (`GIGACHAD_GENAI_HOST_URL`).

<a id="interface-dismiss_findings"></a>

**`dismiss_findings`** · `src/lib/genai_host.py:467-469` · function · ×0 files · ×0 uses

```python
async def dismiss_findings(findings: list[FindingRef], reason: str) -> Acknowledged
```

<a id="interface-finding_details"></a>

**`finding_details`** · `src/lib/genai_host.py:461-464` · function · ×0 files · ×0 uses

```python
async def finding_details(directory: Path, findings: list[FindingRef]) -> FindingDetailsList
```

The details of *findings* in the order asked.

<a id="interface-findings_panel"></a>

**`findings_panel`** · `src/lib/genai_host.py:438-454` · function · ×0 files · ×0 uses

```python
async def findings_panel(
    repository: str,
    directory: Path,
    sessions: list[str] | None,
    exploration: str | None,
    open_sections: list[PanelSection] | None,
) -> FindingsPanel
```

The Findings panel of *repository*, whose primary checkout is *directory*.

<a id="interface-finish_claude_login"></a>

**`finish_claude_login`** · `src/lib/genai_host.py:283-288` · function · ×0 files · ×0 uses

```python
async def finish_claude_login(code: str) -> dict[str, JsonValue]
```

The login the started sign-in ends with. Secret.

<a id="interface-gateway_token"></a>

**`gateway_token`** · `src/lib/genai_host.py:183-192` · function · ×0 files · ×0 uses

```python
def gateway_token() -> str
```

The gateway-only token (`/v1/*`) genai-host wrote on first start, for sandboxed callers. `GenaiHostUnavailable` when absent.

<a id="interface-gateway_url"></a>

**`gateway_url`** · `src/lib/genai_host.py:155-157` · function · ×0 files · ×0 uses

```python
def gateway_url() -> str
```

Base URL of genai-host's OpenAI-compatible completion gateway.

<a id="interface-logger"></a>

**`logger`** · `src/lib/genai_host.py:55` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-memory_edit"></a>

**`memory_edit`** · `src/lib/genai_host.py:309-311` · function · ×0 files · ×0 uses

```python
async def memory_edit(edits: list[object]) -> EditResults
```

Apply the Memory window's *edits* as the user; genai-host's plugin validates them.

<a id="interface-memory_topic"></a>

**`memory_topic`** · `src/lib/genai_host.py:303-306` · function · ×0 files · ×0 uses

```python
async def memory_topic(path: str | None) -> Topic
```

The user memory's topic *path* with its facts.

<a id="interface-memory_tree"></a>

**`memory_tree`** · `src/lib/genai_host.py:297-300` · function · ×0 files · ×0 uses

```python
async def memory_tree(path: str | None) -> list[TopicNode]
```

The user memory's topics below *path*, the whole tree without it.

<a id="interface-open_browser_stream"></a>

**`open_browser_stream`** · `src/lib/genai_host.py:481-487` · function · ×0 files · ×0 uses

```python
async def open_browser_stream(thread_id: str) -> ClientConnection
```

genai-host's stream socket of the thread's browser (`/browser/stream`), `GenaiHostUnavailable` when it cannot be opened.

<a id="interface-put_secret_value"></a>

**`put_secret_value`** · `src/lib/genai_host.py:255-257` · function · ×0 files · ×0 uses

```python
async def put_secret_value(request_id: str, thread_id: str, value: str) -> None
```

Hand genai-host the value answering the thread's secret request *request_id*.

<a id="interface-renew_login"></a>

**`renew_login`** · `src/lib/genai_host.py:260-263` · function · ×0 files · ×0 uses

```python
async def renew_login(provider: str, min_validity: timedelta) -> None
```

Have Pi renew its login for *provider* unless it stays valid for *min_validity*.

<a id="interface-reopen_findings"></a>

**`reopen_findings`** · `src/lib/genai_host.py:472-473` · function · ×0 files · ×0 uses

```python
async def reopen_findings(findings: list[FindingRef]) -> Acknowledged
```

<a id="interface-running_terminal"></a>

**`running_terminal`** · `src/lib/genai_host.py:291-294` · function · ×0 files · ×0 uses

```python
async def running_terminal(thread_id: str) -> RunningTerminal | None
```

Where the thread's running `terminal` processes can be attached to, None when none runs.

<a id="interface-start_claude_login"></a>

**`start_claude_login`** · `src/lib/genai_host.py:278-280` · function · ×0 files · ×0 uses

```python
async def start_claude_login() -> str
```

The page that signs in to a Claude subscription and shows the code for `finish_claude_login`.

<a id="interface-start_findings_clean_up"></a>

**`start_findings_clean_up`** · `src/lib/genai_host.py:476-478` · function · ×0 files · ×0 uses

```python
async def start_findings_clean_up(repository: str, directory: Path) -> Acknowledged
```

<a id="interface-token"></a>

**`token`** · `src/lib/genai_host.py:166-180` · function · ×0 files · ×0 uses

```python
def token() -> str
```

The shared bearer token genai-host wrote on first start, `GenaiHostUnavailable` when there is none.
