# `src/lib/thread_secrets.py`

Handles secrets an agent asks the user for: stores the requests and fetches the answered values.

An agent that needs a password or token opens a request, and the user answers it with a reference into Bitwarden or 1Password or with a literal value. References are resolved through the password manager's command line tool at the moment of use, so no secret reaches the database. Literal values stay in the memory of genai-host, the service that runs the agents' tools; here only the fact is recorded.

Consumes:
- Table `thread_secret_requests`, whose rows depend on a registered agent thread
- The `bw` and `op` command line tools, run with this process's environment: `bw` needs `BW_SESSION`, `op` a signed-in session

Provides:
- Opening a request and waiting until the user answers or declines it, or the time is up
- The value behind an answered reference, fetched anew on every call
- Which of given threads wait for a secret
- A stream of thread ids whose open requests changed, on any backend worker

Invariants:
- A secret value is never stored or logged here; it only goes back to the caller that asked for it to be fetched
- Only an open request can be settled, by a conditional update, so it settles once
- Waiting starts to LISTEN before it reads the state; the other order would miss a settlement in between
- This module is the only reader and writer of `thread_secret_requests`

State:
- Requests with state, reference and whether a literal value answered them, in PostgreSQL
- Changes are announced on the Postgres channel `thread_secrets`, payload the thread id

Facts:
- The timeout lives only in the waiting call, not in the row: when that call dies first, the request stays open until the user settles it or the thread's open requests are declined
- Such a dead request still shows among the thread's open ones, but after an hour the thread no longer counts as waiting
- The one hour maximum is not enforced here on the timeout a caller passes to a request: the tool server route refuses a longer one
- The notification iterator must be closed before its connection: a suspended one holds the connection's lock and closing would hang
- Errors are raised `from None` where the original one carries CLI output, since that may hold the secret
- The first line of a failing CLI's error output becomes the message of the refusal
- Answering with a reference fetches it once and discards the value, so one that does not resolve is refused and the request stays open
- Resolving a request answered with a literal value raises `SecretHandleUnusable`: only genai-host can answer it
- A request open at its timeout is declined so its card disappears; an answer that arrives in that moment still wins
- Callers check thread ownership themselves
- A CLI call blocks for up to 30 seconds, so `answer` and `resolve` belong off the event loop

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/thread_feed.py`](../backend/thread_feed.py.md)
- [`src/lib/secret_allow_list.py`](secret_allow_list.py.md)
- [`src/lib/user_threads.py`](user_threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSecrets`](#interface-ThreadSecrets) | class | ×3 | ×8 | The secret requests of every thread; callers check thread ownership themselves (`lib.thread_owners`). | `src/lib/thread_secrets.py:85-234` |
| [`SecretReferenceRefused`](#interface-SecretReferenceRefused) | class | ×2 | ×2 | A reference that cannot be used: malformed, of another scheme, or not resolvable now. | `src/lib/thread_secrets.py:61-62` |
| [`SecretRequestNotFound`](#interface-SecretRequestNotFound) | class | ×2 | ×2 | No such request for the thread, or it is not in the state the operation needs. | `src/lib/thread_secrets.py:53-54` |
| [`MAX_REQUEST_TIMEOUT_SECONDS`](#interface-MAX_REQUEST_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/thread_secrets.py:42` |
| [`OutcomeState`](#interface-OutcomeState) | constant | ×1 | ×1 |  | `src/lib/thread_secrets.py:50` |
| [`SecretHandleUnusable`](#interface-SecretHandleUnusable) | class | ×1 | ×1 | The thread's request holds no reference to fetch: still open, declined, or answered with a value. | `src/lib/thread_secrets.py:57-58` |
| [`SecretRequest`](#interface-SecretRequest) | class | ×1 | ×1 |  | `src/lib/thread_secrets.py:70-74` |
| [`fetch_reference`](#interface-fetch_reference) | function | ×1 | ×1 | The value behind a `bw://` or `op://` reference, fetched from its CLI now. | `src/lib/thread_secrets.py:242-248` |
| [`BITWARDEN_LOGIN_FIELDS`](#interface-BITWARDEN_LOGIN_FIELDS) | constant | ×0 | ×0 |  | `src/lib/thread_secrets.py:46` |
| [`BITWARDEN_REFERENCE`](#interface-BITWARDEN_REFERENCE) | constant | ×0 | ×0 |  | `src/lib/thread_secrets.py:43` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/lib/thread_secrets.py:40` |
| [`CLI_TIMEOUT_SECONDS`](#interface-CLI_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/thread_secrets.py:41` |
| [`ONE_PASSWORD_REFERENCE`](#interface-ONE_PASSWORD_REFERENCE) | constant | ×0 | ×0 |  | `src/lib/thread_secrets.py:44` |
| [`RequestState`](#interface-RequestState) | constant | ×0 | ×0 |  | `src/lib/thread_secrets.py:48` |
| [`SecretRequestOutcome`](#interface-SecretRequestOutcome) | class | ×0 | ×0 | How a request opened by `ThreadSecrets.request` ended; `request_id` is the handle once answered. | `src/lib/thread_secrets.py:78-82` |
| [`SecretUnresolvable`](#interface-SecretUnresolvable) | class | ×0 | ×0 | The CLI could not fetch the reference's value (locked, signed out, missing item or field, not installed). | `src/lib/thread_secrets.py:65-66` |
| [`SettledState`](#interface-SettledState) | constant | ×0 | ×0 |  | `src/lib/thread_secrets.py:49` |

<a id="interface-ThreadSecrets"></a>

**`ThreadSecrets`** · `src/lib/thread_secrets.py:85-234` · class · ×3 files · ×8 uses

```python
class ThreadSecrets
```

The secret requests of every thread; callers check thread ownership themselves (`lib.thread_owners`).

<a id="interface-SecretReferenceRefused"></a>

**`SecretReferenceRefused`** · `src/lib/thread_secrets.py:61-62` · class · ×2 files · ×2 uses

```python
class SecretReferenceRefused(ValueError)
```

A reference that cannot be used: malformed, of another scheme, or not resolvable now.

<a id="interface-SecretRequestNotFound"></a>

**`SecretRequestNotFound`** · `src/lib/thread_secrets.py:53-54` · class · ×2 files · ×2 uses

```python
class SecretRequestNotFound(LookupError)
```

No such request for the thread, or it is not in the state the operation needs.

<a id="interface-MAX_REQUEST_TIMEOUT_SECONDS"></a>

**`MAX_REQUEST_TIMEOUT_SECONDS`** · `src/lib/thread_secrets.py:42` · constant · ×1 files · ×1 uses

```python
MAX_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-OutcomeState"></a>

**`OutcomeState`** · `src/lib/thread_secrets.py:50` · constant · ×1 files · ×1 uses

```python
OutcomeState
```

<a id="interface-SecretHandleUnusable"></a>

**`SecretHandleUnusable`** · `src/lib/thread_secrets.py:57-58` · class · ×1 files · ×1 uses

```python
class SecretHandleUnusable(SecretRequestNotFound)
```

The thread's request holds no reference to fetch: still open, declined, or answered with a value.

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/lib/thread_secrets.py:70-74` · class · ×1 files · ×1 uses

```python
class SecretRequest
```

<a id="interface-fetch_reference"></a>

**`fetch_reference`** · `src/lib/thread_secrets.py:242-248` · function · ×1 files · ×1 uses

```python
def fetch_reference(reference: str) -> str
```

The value behind a `bw://` or `op://` reference, fetched from its CLI now.

<a id="interface-BITWARDEN_LOGIN_FIELDS"></a>

**`BITWARDEN_LOGIN_FIELDS`** · `src/lib/thread_secrets.py:46` · constant · ×0 files · ×0 uses

```python
BITWARDEN_LOGIN_FIELDS
```

<a id="interface-BITWARDEN_REFERENCE"></a>

**`BITWARDEN_REFERENCE`** · `src/lib/thread_secrets.py:43` · constant · ×0 files · ×0 uses

```python
BITWARDEN_REFERENCE
```

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/lib/thread_secrets.py:40` · constant · ×0 files · ×0 uses

```python
CHANNEL
```

<a id="interface-CLI_TIMEOUT_SECONDS"></a>

**`CLI_TIMEOUT_SECONDS`** · `src/lib/thread_secrets.py:41` · constant · ×0 files · ×0 uses

```python
CLI_TIMEOUT_SECONDS
```

<a id="interface-ONE_PASSWORD_REFERENCE"></a>

**`ONE_PASSWORD_REFERENCE`** · `src/lib/thread_secrets.py:44` · constant · ×0 files · ×0 uses

```python
ONE_PASSWORD_REFERENCE
```

<a id="interface-RequestState"></a>

**`RequestState`** · `src/lib/thread_secrets.py:48` · constant · ×0 files · ×0 uses

```python
RequestState
```

<a id="interface-SecretRequestOutcome"></a>

**`SecretRequestOutcome`** · `src/lib/thread_secrets.py:78-82` · class · ×0 files · ×0 uses

```python
class SecretRequestOutcome
```

How a request opened by `ThreadSecrets.request` ended; `request_id` is the handle once answered.

<a id="interface-SecretUnresolvable"></a>

**`SecretUnresolvable`** · `src/lib/thread_secrets.py:65-66` · class · ×0 files · ×0 uses

```python
class SecretUnresolvable(SecretReferenceRefused)
```

The CLI could not fetch the reference's value (locked, signed out, missing item or field, not installed).

<a id="interface-SettledState"></a>

**`SettledState`** · `src/lib/thread_secrets.py:49` · constant · ×0 files · ×0 uses

```python
SettledState
```
