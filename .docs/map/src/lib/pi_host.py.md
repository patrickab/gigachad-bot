# `src/lib/pi_host.py`

The backend's only client of pi-host: HTTP calls, WS opener, factory calls, validated contract models.

Consumes:
- pi-host HTTP/WS
- shared bearer token file

Provides:
- open_session, list/close/archive/delete session, entries, search
- factory_call, factory_actions
- open_websocket
- gateway_url, gateway_token

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)
- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/learnharness_config.py`](learnharness_config.py.md)
- [`src/lib/pi_models.py`](pi_models.py.md)
- [`src/lib/provider_usage.py`](provider_usage.py.md)
- [`src/lib/repository_index.py`](repository_index.py.md)
- [`src/lib/research.py`](research.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Repository`](#interface-Repository) | class | ×1 | ×10 |  | `src/lib/pi_host.py:280-282` |
| [`CHILD_TIMEOUT_SECONDS`](#interface-CHILD_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:45` |
| [`CLOSE_TIMEOUT_SECONDS`](#interface-CLOSE_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:47` |
| [`ContractModel`](#interface-ContractModel) | class | ×0 | ×0 | pi-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/pi_host.py:109-112` |
| [`DEFAULT_URL`](#interface-DEFAULT_URL) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:41` |
| [`DEV_ROOT`](#interface-DEV_ROOT) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:55` |
| [`FACTORY_CALL_TIMEOUT_SECONDS`](#interface-FACTORY_CALL_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:95` |
| [`FACTORY_ERROR_CODES`](#interface-FACTORY_ERROR_CODES) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:93` |
| [`FACTORY_PLUGIN_HINT`](#interface-FACTORY_PLUGIN_HINT) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:85` |
| [`FACTORY_PLUGIN_SOURCE`](#interface-FACTORY_PLUGIN_SOURCE) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:84` |
| [`FactoryCallError`](#interface-FactoryCallError) | class | ×0 | ×0 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/pi_host.py:98-106` |
| [`FactoryErrorCode`](#interface-FactoryErrorCode) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:92` |
| [`FactoryPluginMissing`](#interface-FactoryPluginMissing) | class | ×0 | ×0 | Pi has no factory plugin: the message names where it comes from. | `src/lib/pi_host.py:88-89` |
| [`FactoryState`](#interface-FactoryState) | class | ×0 | ×0 | A factory task's state as its session file last recorded it (a `factory-state` entry), `at` its timestamp. `state` is… | `src/lib/pi_host.py:127-134` |
| [`FileList`](#interface-FileList) | class | ×0 | ×0 |  | `src/lib/pi_host.py:215-216` |
| [`FileMatch`](#interface-FileMatch) | class | ×0 | ×0 |  | `src/lib/pi_host.py:210-212` |
| [`ForkPoint`](#interface-ForkPoint) | class | ×0 | ×0 |  | `src/lib/pi_host.py:190-192` |
| [`HOME`](#interface-HOME) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:54` |
| [`Health`](#interface-Health) | class | ×0 | ×0 |  | `src/lib/pi_host.py:274-276` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:52` |
| [`LiveStatus`](#interface-LiveStatus) | class | ×0 | ×0 |  | `src/lib/pi_host.py:121-124` |
| [`ModelChoice`](#interface-ModelChoice) | class | ×0 | ×0 |  | `src/lib/pi_host.py:181-183` |
| [`PiHostBadResponse`](#interface-PiHostBadResponse) | class | ×0 | ×0 | pi-host answered with a shape this adapter does not know, the message names the field. | `src/lib/pi_host.py:71-72` |
| [`PiHostRejected`](#interface-PiHostRejected) | class | ×0 | ×0 | pi-host refused the request: `status` and `body` (its JSON, else its text) are its own. | `src/lib/pi_host.py:75-80` |
| [`PiHostUnavailable`](#interface-PiHostUnavailable) | class | ×0 | ×0 | pi-host does not answer, or its token file is missing (it never started). | `src/lib/pi_host.py:67-68` |
| [`PiSettings`](#interface-PiSettings) | class | ×0 | ×0 | pi-host's own settings: `auto_resume` reopens runs a restart interrupted (off by default). | `src/lib/pi_host.py:268-271` |
| [`Profile`](#interface-Profile) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:118` |
| [`REPOSITORIES_ROOT`](#interface-REPOSITORIES_ROOT) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:53` |
| [`Resume`](#interface-Resume) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:207` |
| [`ResumeById`](#interface-ResumeById) | class | ×0 | ×0 | The session *session_id*, 404 `not_found` when pi-host knows none. | `src/lib/pi_host.py:201-204` |
| [`ResumeFork`](#interface-ResumeFork) | class | ×0 | ×0 | A new session with the branch of *session_path* from the root to *entry_id* (inclusive); the leaf clones. | `src/lib/pi_host.py:195-198` |
| [`ResumeFromFile`](#interface-ResumeFromFile) | class | ×0 | ×0 |  | `src/lib/pi_host.py:186-187` |
| [`SCAN_DEPTH`](#interface-SCAN_DEPTH) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:56` |
| [`SCAN_SKIP`](#interface-SCAN_SKIP) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:57` |
| [`SLOW_SECONDS`](#interface-SLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:49` |
| [`SearchHit`](#interface-SearchHit) | class | ×0 | ×0 | A session matching a transcript search (M24): the text around the hit and the entry holding it, and its best few hits. | `src/lib/pi_host.py:238-245` |
| [`SearchResult`](#interface-SearchResult) | class | ×0 | ×0 |  | `src/lib/pi_host.py:255-256` |
| [`SessionAnswer`](#interface-SessionAnswer) | class | ×0 | ×0 |  | `src/lib/pi_host.py:177-178` |
| [`SessionEntries`](#interface-SessionEntries) | class | ×0 | ×0 | The persisted entries of a session file, pi's own shapes (`session-format.md`) passed through untouched. | `src/lib/pi_host.py:248-252` |
| [`SessionInfo`](#interface-SessionInfo) | class | ×0 | ×0 |  | `src/lib/pi_host.py:146-170` |
| [`SessionList`](#interface-SessionList) | class | ×0 | ×0 |  | `src/lib/pi_host.py:173-174` |
| [`SessionMatch`](#interface-SessionMatch) | class | ×0 | ×0 | One hit in a session: the *ordinal*th match (text order) in the user or assistant text of entry *entry_id*, with the… | `src/lib/pi_host.py:219-228` |
| [`SessionMatches`](#interface-SessionMatches) | class | ×0 | ×0 | A session's best hits, ranked, and how many it has in all. | `src/lib/pi_host.py:231-235` |
| [`SessionUsage`](#interface-SessionUsage) | class | ×0 | ×0 | What a session's models used: its assistant answers plus the reviews a factory task recorded. `input` counts cache… | `src/lib/pi_host.py:137-143` |
| [`TurnDeleted`](#interface-TurnDeleted) | class | ×0 | ×0 | What a turn delete removed: session entries, and the sha256 of the tool images whose files went. `not_removed`: the… | `src/lib/pi_host.py:259-265` |
| [`archive_session`](#interface-archive_session) | function | ×0 | ×0 | Move the session file into the archive, 409 while it is live. | `src/lib/pi_host.py:459-461` |
| [`base_url`](#interface-base_url) | function | ×0 | ×0 | Base URL the backend reaches pi-host at (`GIGACHAD_PI_HOST_URL`). | `src/lib/pi_host.py:285-287` |
| [`close_session`](#interface-close_session) | function | ×0 | ×0 | Stop the session's Pi child, its file stays. | `src/lib/pi_host.py:454-456` |
| [`delete_session`](#interface-delete_session) | function | ×0 | ×0 | Remove the session file and its sidecar, stopping a live child first. 404 for an unknown session. | `src/lib/pi_host.py:549-551` |
| [`delete_turn`](#interface-delete_turn) | function | ×0 | ×0 | Remove the turn that *entry_id* (a user prompt) starts from the session file: `turn` that turn, `end` it and all later… | `src/lib/pi_host.py:554-561` |
| [`factory_actions`](#interface-factory_actions) | function | ×0 | ×0 | The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything. | `src/lib/pi_host.py:521-526` |
| [`factory_call`](#interface-factory_call) | function | ×0 | ×0 | Run the factory core's *action* with *params* and return its result, plain JSON as the core gives it. | `src/lib/pi_host.py:509-518` |
| [`find_files`](#interface-find_files) | function | ×0 | ×0 | Files of *cwd*, relative paths, unranked and whole unless *limit* is given (K6: the UI ranks it). | `src/lib/pi_host.py:473-478` |
| [`gateway_token`](#interface-gateway_token) | function | ×0 | ×0 | The gateway-only token (`/v1/*`) pi-host wrote on first start, for sandboxed callers. `PiHostUnavailable` when absent. | `src/lib/pi_host.py:319-329` |
| [`gateway_url`](#interface-gateway_url) | function | ×0 | ×0 | Base URL of pi-host's OpenAI-compatible completion gateway. | `src/lib/pi_host.py:290-292` |
| [`get_settings`](#interface-get_settings) | function | ×0 | ×0 |  | `src/lib/pi_host.py:401-402` |
| [`health`](#interface-health) | function | ×0 | ×0 |  | `src/lib/pi_host.py:397-398` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Sessions newest first, of *cwd* when given, from the archive when *archived*. | `src/lib/pi_host.py:409-414` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:51` |
| [`media`](#interface-media) | function | ×0 | ×0 | The tool image stored under *media_hash* (sha256 of its bytes) and its content type. `PiHostRejected` 404 if unknown. | `src/lib/pi_host.py:391-394` |
| [`open_session`](#interface-open_session) | function | ×0 | ×0 | Spawn a *profile* session in *cwd*, or return the live one; a fork writes its file first. A session file held elsewhere… | `src/lib/pi_host.py:417-451` |
| [`open_websocket`](#interface-open_websocket) | function | ×0 | ×0 | Connect to pi-host's `/ws` with the bearer token and no `Origin`, `PiHostUnavailable` when it refuses or is down. | `src/lib/pi_host.py:576-584` |
| [`pin_session`](#interface-pin_session) | function | ×0 | ×0 | Pin (never idle-evicted) or unpin the session. | `src/lib/pi_host.py:468-470` |
| [`repository_name`](#interface-repository_name) | function | ×0 | ×0 | The name `scan_repositories` gives *folder*: plain `&lt;folder>` directly under `~/git` or `~/dev`, else `&lt;path from ~>`,… | `src/lib/pi_host.py:608-613` |
| [`restore_session`](#interface-restore_session) | function | ×0 | ×0 |  | `src/lib/pi_host.py:464-465` |
| [`scan_repositories`](#interface-scan_repositories) | function | ×0 | ×0 | Walk the disk for where a session may start, by name: every folder directly under `~/git`, every folder directly under… | `src/lib/pi_host.py:616-631` |
| [`search_sessions`](#interface-search_sessions) | function | ×0 | ×0 | Live sessions whose user and assistant text matches *query*, best first, newest first on ties (M24). | `src/lib/pi_host.py:564-567` |
| [`session_entries`](#interface-session_entries) | function | ×0 | ×0 | Every persisted entry of the session in append order, read from its file; with *turns* only the active branch's last… | `src/lib/pi_host.py:529-546` |
| [`session_matches`](#interface-session_matches) | function | ×0 | ×0 | The best *limit* hits of one session's transcript for *query*, ranked, each addressed by entry id and ordinal. | `src/lib/pi_host.py:570-573` |
| [`set_settings`](#interface-set_settings) | function | ×0 | ×0 |  | `src/lib/pi_host.py:405-406` |
| [`token`](#interface-token) | function | ×0 | ×0 | The shared bearer token pi-host wrote on first start, `PiHostUnavailable` when there is none. | `src/lib/pi_host.py:302-316` |

<a id="interface-Repository"></a>

**`Repository`** · `src/lib/pi_host.py:280-282` · class · ×1 files · ×10 uses

```python
class Repository
```

<a id="interface-CHILD_TIMEOUT_SECONDS"></a>

**`CHILD_TIMEOUT_SECONDS`** · `src/lib/pi_host.py:45` · constant · ×0 files · ×0 uses

```python
CHILD_TIMEOUT_SECONDS
```

<a id="interface-CLOSE_TIMEOUT_SECONDS"></a>

**`CLOSE_TIMEOUT_SECONDS`** · `src/lib/pi_host.py:47` · constant · ×0 files · ×0 uses

```python
CLOSE_TIMEOUT_SECONDS
```

<a id="interface-ContractModel"></a>

**`ContractModel`** · `src/lib/pi_host.py:109-112` · class · ×0 files · ×0 uses

```python
class ContractModel(BaseModel)
```

pi-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

<a id="interface-DEFAULT_URL"></a>

**`DEFAULT_URL`** · `src/lib/pi_host.py:41` · constant · ×0 files · ×0 uses

```python
DEFAULT_URL
```

<a id="interface-DEV_ROOT"></a>

**`DEV_ROOT`** · `src/lib/pi_host.py:55` · constant · ×0 files · ×0 uses

```python
DEV_ROOT
```

<a id="interface-FACTORY_CALL_TIMEOUT_SECONDS"></a>

**`FACTORY_CALL_TIMEOUT_SECONDS`** · `src/lib/pi_host.py:95` · constant · ×0 files · ×0 uses

```python
FACTORY_CALL_TIMEOUT_SECONDS
```

<a id="interface-FACTORY_ERROR_CODES"></a>

**`FACTORY_ERROR_CODES`** · `src/lib/pi_host.py:93` · constant · ×0 files · ×0 uses

```python
FACTORY_ERROR_CODES: tuple[FactoryErrorCode, ...]
```

<a id="interface-FACTORY_PLUGIN_HINT"></a>

**`FACTORY_PLUGIN_HINT`** · `src/lib/pi_host.py:85` · constant · ×0 files · ×0 uses

```python
FACTORY_PLUGIN_HINT
```

<a id="interface-FACTORY_PLUGIN_SOURCE"></a>

**`FACTORY_PLUGIN_SOURCE`** · `src/lib/pi_host.py:84` · constant · ×0 files · ×0 uses

```python
FACTORY_PLUGIN_SOURCE
```

<a id="interface-FactoryCallError"></a>

**`FactoryCallError`** · `src/lib/pi_host.py:98-106` · class · ×0 files · ×0 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

<a id="interface-FactoryErrorCode"></a>

**`FactoryErrorCode`** · `src/lib/pi_host.py:92` · constant · ×0 files · ×0 uses

```python
FactoryErrorCode
```

<a id="interface-FactoryPluginMissing"></a>

**`FactoryPluginMissing`** · `src/lib/pi_host.py:88-89` · class · ×0 files · ×0 uses

```python
class FactoryPluginMissing(RuntimeError)
```

Pi has no factory plugin: the message names where it comes from.

<a id="interface-FactoryState"></a>

**`FactoryState`** · `src/lib/pi_host.py:127-134` · class · ×0 files · ×0 uses

```python
class FactoryState(ContractModel)
```

A factory task's state as its session file last recorded it (a `factory-state` entry), `at` its timestamp. `state`
is the factory's own, unchecked: the factory owns the list of states.

<a id="interface-FileList"></a>

**`FileList`** · `src/lib/pi_host.py:215-216` · class · ×0 files · ×0 uses

```python
class FileList(ContractModel)
```

<a id="interface-FileMatch"></a>

**`FileMatch`** · `src/lib/pi_host.py:210-212` · class · ×0 files · ×0 uses

```python
class FileMatch(ContractModel)
```

<a id="interface-ForkPoint"></a>

**`ForkPoint`** · `src/lib/pi_host.py:190-192` · class · ×0 files · ×0 uses

```python
class ForkPoint(ContractModel)
```

<a id="interface-HOME"></a>

**`HOME`** · `src/lib/pi_host.py:54` · constant · ×0 files · ×0 uses

```python
HOME
```

<a id="interface-Health"></a>

**`Health`** · `src/lib/pi_host.py:274-276` · class · ×0 files · ×0 uses

```python
class Health(ContractModel)
```

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/pi_host.py:52` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-LiveStatus"></a>

**`LiveStatus`** · `src/lib/pi_host.py:121-124` · class · ×0 files · ×0 uses

```python
class LiveStatus(ContractModel)
```

<a id="interface-ModelChoice"></a>

**`ModelChoice`** · `src/lib/pi_host.py:181-183` · class · ×0 files · ×0 uses

```python
class ModelChoice(ContractModel)
```

<a id="interface-PiHostBadResponse"></a>

**`PiHostBadResponse`** · `src/lib/pi_host.py:71-72` · class · ×0 files · ×0 uses

```python
class PiHostBadResponse(UpstreamContractError)
```

pi-host answered with a shape this adapter does not know, the message names the field.

<a id="interface-PiHostRejected"></a>

**`PiHostRejected`** · `src/lib/pi_host.py:75-80` · class · ×0 files · ×0 uses

```python
class PiHostRejected(UpstreamRequestFailed)
```

pi-host refused the request: `status` and `body` (its JSON, else its text) are its own.

<a id="interface-PiHostUnavailable"></a>

**`PiHostUnavailable`** · `src/lib/pi_host.py:67-68` · class · ×0 files · ×0 uses

```python
class PiHostUnavailable(UpstreamUnavailable)
```

pi-host does not answer, or its token file is missing (it never started).

<a id="interface-PiSettings"></a>

**`PiSettings`** · `src/lib/pi_host.py:268-271` · class · ×0 files · ×0 uses

```python
class PiSettings(ContractModel)
```

pi-host's own settings: `auto_resume` reopens runs a restart interrupted (off by default).

<a id="interface-Profile"></a>

**`Profile`** · `src/lib/pi_host.py:118` · constant · ×0 files · ×0 uses

```python
Profile
```

<a id="interface-REPOSITORIES_ROOT"></a>

**`REPOSITORIES_ROOT`** · `src/lib/pi_host.py:53` · constant · ×0 files · ×0 uses

```python
REPOSITORIES_ROOT
```

<a id="interface-Resume"></a>

**`Resume`** · `src/lib/pi_host.py:207` · constant · ×0 files · ×0 uses

```python
Resume
```

<a id="interface-ResumeById"></a>

**`ResumeById`** · `src/lib/pi_host.py:201-204` · class · ×0 files · ×0 uses

```python
class ResumeById(ContractModel)
```

The session *session_id*, 404 `not_found` when pi-host knows none.

<a id="interface-ResumeFork"></a>

**`ResumeFork`** · `src/lib/pi_host.py:195-198` · class · ×0 files · ×0 uses

```python
class ResumeFork(ContractModel)
```

A new session with the branch of *session_path* from the root to *entry_id* (inclusive); the leaf clones.

<a id="interface-ResumeFromFile"></a>

**`ResumeFromFile`** · `src/lib/pi_host.py:186-187` · class · ×0 files · ×0 uses

```python
class ResumeFromFile(ContractModel)
```

<a id="interface-SCAN_DEPTH"></a>

**`SCAN_DEPTH`** · `src/lib/pi_host.py:56` · constant · ×0 files · ×0 uses

```python
SCAN_DEPTH
```

<a id="interface-SCAN_SKIP"></a>

**`SCAN_SKIP`** · `src/lib/pi_host.py:57` · constant · ×0 files · ×0 uses

```python
SCAN_SKIP
```

<a id="interface-SLOW_SECONDS"></a>

**`SLOW_SECONDS`** · `src/lib/pi_host.py:49` · constant · ×0 files · ×0 uses

```python
SLOW_SECONDS
```

<a id="interface-SearchHit"></a>

**`SearchHit`** · `src/lib/pi_host.py:238-245` · class · ×0 files · ×0 uses

```python
class SearchHit(ContractModel)
```

A session matching a transcript search (M24): the text around the hit and the entry holding it, and its best
few hits.

<a id="interface-SearchResult"></a>

**`SearchResult`** · `src/lib/pi_host.py:255-256` · class · ×0 files · ×0 uses

```python
class SearchResult(ContractModel)
```

<a id="interface-SessionAnswer"></a>

**`SessionAnswer`** · `src/lib/pi_host.py:177-178` · class · ×0 files · ×0 uses

```python
class SessionAnswer(ContractModel)
```

<a id="interface-SessionEntries"></a>

**`SessionEntries`** · `src/lib/pi_host.py:248-252` · class · ×0 files · ×0 uses

```python
class SessionEntries(ContractModel)
```

The persisted entries of a session file, pi's own shapes (`session-format.md`) passed through untouched.

<a id="interface-SessionInfo"></a>

**`SessionInfo`** · `src/lib/pi_host.py:146-170` · class · ×0 files · ×0 uses

```python
class SessionInfo(ContractModel)
```

<a id="interface-SessionList"></a>

**`SessionList`** · `src/lib/pi_host.py:173-174` · class · ×0 files · ×0 uses

```python
class SessionList(ContractModel)
```

<a id="interface-SessionMatch"></a>

**`SessionMatch`** · `src/lib/pi_host.py:219-228` · class · ×0 files · ×0 uses

```python
class SessionMatch(ContractModel)
```

One hit in a session: the *ordinal*th match (text order) in the user or assistant text of entry *entry_id*,
with the text around it.

<a id="interface-SessionMatches"></a>

**`SessionMatches`** · `src/lib/pi_host.py:231-235` · class · ×0 files · ×0 uses

```python
class SessionMatches(ContractModel)
```

A session's best hits, ranked, and how many it has in all.

<a id="interface-SessionUsage"></a>

**`SessionUsage`** · `src/lib/pi_host.py:137-143` · class · ×0 files · ×0 uses

```python
class SessionUsage(ContractModel)
```

What a session's models used: its assistant answers plus the reviews a factory task recorded. `input` counts cache
reads and writes too, `cost` is in dollars.

<a id="interface-TurnDeleted"></a>

**`TurnDeleted`** · `src/lib/pi_host.py:259-265` · class · ×0 files · ×0 uses

```python
class TurnDeleted(ContractModel)
```

What a turn delete removed: session entries, and the sha256 of the tool images whose files went. `not_removed`: the
pastes and media hashes a cleanup after the rewrite could not remove, still on disk.

<a id="interface-archive_session"></a>

**`archive_session`** · `src/lib/pi_host.py:459-461` · function · ×0 files · ×0 uses

```python
async def archive_session(session_id: str) -> SessionInfo
```

Move the session file into the archive, 409 while it is live.

<a id="interface-base_url"></a>

**`base_url`** · `src/lib/pi_host.py:285-287` · function · ×0 files · ×0 uses

```python
def base_url() -> str
```

Base URL the backend reaches pi-host at (`GIGACHAD_PI_HOST_URL`).

<a id="interface-close_session"></a>

**`close_session`** · `src/lib/pi_host.py:454-456` · function · ×0 files · ×0 uses

```python
async def close_session(session_id: str) -> None
```

Stop the session's Pi child, its file stays.

<a id="interface-delete_session"></a>

**`delete_session`** · `src/lib/pi_host.py:549-551` · function · ×0 files · ×0 uses

```python
async def delete_session(session_id: str) -> None
```

Remove the session file and its sidecar, stopping a live child first. 404 for an unknown session.

<a id="interface-delete_turn"></a>

**`delete_turn`** · `src/lib/pi_host.py:554-561` · function · ×0 files · ×0 uses

```python
async def delete_turn(session_id: str, entry_id: str, through: Literal["turn", "end"]) -> TurnDeleted
```

Remove the turn that *entry_id* (a user prompt) starts from the session file: `turn` that turn, `end` it and all later ones.

pi-host stops the child, rewrites the file and starts it again, so the timeout is the child's. 409 `running`, `compacted`,
`locked` or `changed`, 404 unknown session or entry, 400 not a prompt: `PiHostRejected`.

<a id="interface-factory_actions"></a>

**`factory_actions`** · `src/lib/pi_host.py:521-526` · function · ×0 files · ×0 uses

```python
async def factory_actions() -> dict[str, Any]
```

The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything.

<a id="interface-factory_call"></a>

**`factory_call`** · `src/lib/pi_host.py:509-518` · function · ×0 files · ×0 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

Run the factory core's *action* with *params* and return its result, plain JSON as the core gives it.

- *origin*: the calling Pi session, sent beside the params; pi-host runs the CLI with it as `PI_SESSION_ID`
- `FactoryCallError` when the core refuses, `FactoryPluginMissing` when Pi has no factory plugin

<a id="interface-find_files"></a>

**`find_files`** · `src/lib/pi_host.py:473-478` · function · ×0 files · ×0 uses

```python
async def find_files(cwd: str, limit: int | None = None) -> list[FileMatch]
```

Files of *cwd*, relative paths, unranked and whole unless *limit* is given (K6: the UI ranks it).

<a id="interface-gateway_token"></a>

**`gateway_token`** · `src/lib/pi_host.py:319-329` · function · ×0 files · ×0 uses

```python
def gateway_token() -> str
```

The gateway-only token (`/v1/*`) pi-host wrote on first start, for sandboxed callers. `PiHostUnavailable` when absent.

<a id="interface-gateway_url"></a>

**`gateway_url`** · `src/lib/pi_host.py:290-292` · function · ×0 files · ×0 uses

```python
def gateway_url() -> str
```

Base URL of pi-host's OpenAI-compatible completion gateway.

<a id="interface-get_settings"></a>

**`get_settings`** · `src/lib/pi_host.py:401-402` · function · ×0 files · ×0 uses

```python
async def get_settings() -> PiSettings
```

<a id="interface-health"></a>

**`health`** · `src/lib/pi_host.py:397-398` · function · ×0 files · ×0 uses

```python
async def health() -> Health
```

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/pi_host.py:409-414` · function · ×0 files · ×0 uses

```python
async def list_sessions(cwd: str | None, *, archived: bool) -> list[SessionInfo]
```

Sessions newest first, of *cwd* when given, from the archive when *archived*.

<a id="interface-logger"></a>

**`logger`** · `src/lib/pi_host.py:51` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-media"></a>

**`media`** · `src/lib/pi_host.py:391-394` · function · ×0 files · ×0 uses

```python
async def media(media_hash: str) -> tuple[bytes, str]
```

The tool image stored under *media_hash* (sha256 of its bytes) and its content type. `PiHostRejected` 404 if unknown.

<a id="interface-open_session"></a>

**`open_session`** · `src/lib/pi_host.py:417-451` · function · ×0 files · ×0 uses

```python
async def open_session(
    cwd: str,
    resume: Resume,
    *,
    model: ModelChoice | None = None,
    thinking: str | None = None,
    profile: Profile = "coding",
    system_prompt: str | None = None,
    tools: list[str] | None = None,
    takeover: bool = False,
) -> SessionInfo
```

Spawn a *profile* session in *cwd*, or return the live one; a fork writes its file first. A session file held
elsewhere answers 409 `locked`, one a foreign Pi process holds (its holder marker) 409 `held` with `holder.pid`
(*takeover* ends that process when it is idle, else 409 `holder_running`, `holder_unknown` or `holder_alive`), an
unknown fork source, entry or session id 404, a live session of the other profile 409 `profile_mismatch`.

- `document` needs *system_prompt* (sent on every create and resume, Pi keeps it per process), *tools* restricts it
  to those tools and nothing discovered. `coding` takes neither

<a id="interface-open_websocket"></a>

**`open_websocket`** · `src/lib/pi_host.py:576-584` · function · ×0 files · ×0 uses

```python
async def open_websocket() -> ClientConnection
```

Connect to pi-host's `/ws` with the bearer token and no `Origin`, `PiHostUnavailable` when it refuses or is down.

<a id="interface-pin_session"></a>

**`pin_session`** · `src/lib/pi_host.py:468-470` · function · ×0 files · ×0 uses

```python
async def pin_session(session_id: str, pinned: bool) -> SessionInfo
```

Pin (never idle-evicted) or unpin the session.

<a id="interface-repository_name"></a>

**`repository_name`** · `src/lib/pi_host.py:608-613` · function · ×0 files · ×0 uses

```python
def repository_name(folder: Path) -> str
```

The name `scan_repositories` gives *folder*: plain `<folder>` directly under `~/git` or `~/dev`, else
`<path from ~>`, the absolute path outside `~`.

<a id="interface-restore_session"></a>

**`restore_session`** · `src/lib/pi_host.py:464-465` · function · ×0 files · ×0 uses

```python
async def restore_session(session_id: str) -> SessionInfo
```

<a id="interface-scan_repositories"></a>

**`scan_repositories`** · `src/lib/pi_host.py:616-631` · function · ×0 files · ×0 uses

```python
def scan_repositories() -> list[Repository]
```

Walk the disk for where a session may start, by name: every folder directly under `~/git`, every folder
directly under `~/dev` and every Git checkout found within `SCAN_DEPTH` levels of `~` (names: `repository_name`).

- Takes seconds on a full home folder: requests read the stored list (`repository_index`), never this

<a id="interface-search_sessions"></a>

**`search_sessions`** · `src/lib/pi_host.py:564-567` · function · ×0 files · ×0 uses

```python
async def search_sessions(query: str, limit: int = 20) -> list[SearchHit]
```

Live sessions whose user and assistant text matches *query*, best first, newest first on ties (M24).

<a id="interface-session_entries"></a>

**`session_entries`** · `src/lib/pi_host.py:529-546` · function · ×0 files · ×0 uses

```python
async def session_entries(
    session_id: str,
    turns: int | None = None,
    *,
    custom_type: str | None = None,
    since: str | None = None,
    assistant: bool = False,
) -> SessionEntries
```

Every persisted entry of the session in append order, read from its file; with *turns* only the active branch's
last *turns* turns.

- *custom_type* keeps only the `custom` entries whose `customType` starts with it, *since* those after that entry
  id (400 `invalid_since` for an unknown one). `leaf_id` is then the file's last entry. Neither goes with *turns*
- *assistant* adds the assistant answers among them, cut to `text`, `model`, `stopReason` and `usage`

<a id="interface-session_matches"></a>

**`session_matches`** · `src/lib/pi_host.py:570-573` · function · ×0 files · ×0 uses

```python
async def session_matches(session_id: str, query: str, limit: int = 50) -> SessionMatches
```

The best *limit* hits of one session's transcript for *query*, ranked, each addressed by entry id and ordinal.

<a id="interface-set_settings"></a>

**`set_settings`** · `src/lib/pi_host.py:405-406` · function · ×0 files · ×0 uses

```python
async def set_settings(*, auto_resume: bool) -> PiSettings
```

<a id="interface-token"></a>

**`token`** · `src/lib/pi_host.py:302-316` · function · ×0 files · ×0 uses

```python
def token() -> str
```

The shared bearer token pi-host wrote on first start, `PiHostUnavailable` when there is none.
