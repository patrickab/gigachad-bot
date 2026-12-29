# `src/lib/threads/thread_secrets.py`

Handles an agent thread's requests for a secret from the user, fetched from Bitwarden or 1Password.

Consumes:
- The `thread_secret_requests` table and its `NOTIFY` channel
- The `bw` and `op` command line tools on the server

Provides:
- `ThreadSecrets`: open, answer, decline and await requests, and fetch an answered one's value
- `fetch_reference` for `bw://<item>/<field>` and `op://<vault>/<item>/<field>`

Invariants:
- No secret value is stored or logged: a reference is fetched at each use, a typed value is held by genai-host
- A request given to the browser carries neither reference nor value
- A caller must not wait longer than 3600 s, which this file does not enforce: reads decline open requests older than 3660 s
- CLI errors that could carry secret output are raised `from None`

Facts:
- Callers check ownership
- A reference is fetched once before it answers a request; a failing one leaves the request open
- A request answered with a value has nothing to resolve and raises `SecretHandleUnusable`
- `wait` starts listening before it reads the state, so no settlement is missed

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/storage/postgres_pool.py`](../storage/postgres_pool.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/threads/secret_allow_list.py`](secret_allow_list.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSecrets`](#interface-ThreadSecrets) | class | ×3 | ×8 | The secret requests of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_secrets.py:78-217` |
| [`SecretReferenceRefused`](#interface-SecretReferenceRefused) | class | ×2 | ×2 | A reference that cannot be used: malformed, of another scheme, or not resolvable now. | `src/lib/threads/thread_secrets.py:52-53` |
| [`SecretRequestNotFound`](#interface-SecretRequestNotFound) | class | ×2 | ×2 | The thread has no such request, or it is not in the state the operation needs. | `src/lib/threads/thread_secrets.py:44-45` |
| [`MAX_REQUEST_TIMEOUT_SECONDS`](#interface-MAX_REQUEST_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:32` |
| [`OutcomeState`](#interface-OutcomeState) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:41` |
| [`SecretHandleUnusable`](#interface-SecretHandleUnusable) | class | ×1 | ×1 | The request holds no reference to fetch: still open, declined, or answered with a value. | `src/lib/threads/thread_secrets.py:48-49` |
| [`SecretRequest`](#interface-SecretRequest) | class | ×1 | ×1 | An open request as the browser gets it: never give it the reference or the value. | `src/lib/threads/thread_secrets.py:61-69` |
| [`fetch_reference`](#interface-fetch_reference) | function | ×1 | ×1 | The value behind `bw://&lt;item>/&lt;field>` or `op://&lt;vault>/&lt;item>/&lt;field>`, fetched from its password manager now. | `src/lib/threads/thread_secrets.py:237-243` |
| [`ABANDONED_AFTER_SECONDS`](#interface-ABANDONED_AFTER_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_secrets.py:34` |
| [`BITWARDEN_LOGIN_FIELDS`](#interface-BITWARDEN_LOGIN_FIELDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_secrets.py:37` |
| [`BITWARDEN_REFERENCE`](#interface-BITWARDEN_REFERENCE) | constant | ×0 | ×0 |  | `src/lib/threads/thread_secrets.py:35` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_secrets.py:30` |
| [`CLI_TIMEOUT_SECONDS`](#interface-CLI_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_secrets.py:31` |
| [`ONE_PASSWORD_REFERENCE`](#interface-ONE_PASSWORD_REFERENCE) | constant | ×0 | ×0 |  | `src/lib/threads/thread_secrets.py:36` |
| [`RequestState`](#interface-RequestState) | constant | ×0 | ×0 |  | `src/lib/threads/thread_secrets.py:39` |
| [`SecretRequestOutcome`](#interface-SecretRequestOutcome) | class | ×0 | ×0 |  | `src/lib/threads/thread_secrets.py:73-75` |
| [`SecretUnresolvable`](#interface-SecretUnresolvable) | class | ×0 | ×0 | The CLI could not fetch the reference's value (locked, signed out, missing item or field, not installed). | `src/lib/threads/thread_secrets.py:56-57` |
| [`SettledState`](#interface-SettledState) | constant | ×0 | ×0 |  | `src/lib/threads/thread_secrets.py:40` |

<a id="interface-ThreadSecrets"></a>

**`ThreadSecrets`** · `src/lib/threads/thread_secrets.py:78-217` · class · ×3 files · ×8 uses

```python
class ThreadSecrets
```

The secret requests of every thread; whether the user owns the thread is for the caller to check.

<a id="interface-SecretReferenceRefused"></a>

**`SecretReferenceRefused`** · `src/lib/threads/thread_secrets.py:52-53` · class · ×2 files · ×2 uses

```python
class SecretReferenceRefused(ValueError)
```

A reference that cannot be used: malformed, of another scheme, or not resolvable now.

<a id="interface-SecretRequestNotFound"></a>

**`SecretRequestNotFound`** · `src/lib/threads/thread_secrets.py:44-45` · class · ×2 files · ×2 uses

```python
class SecretRequestNotFound(LookupError)
```

The thread has no such request, or it is not in the state the operation needs.

<a id="interface-MAX_REQUEST_TIMEOUT_SECONDS"></a>

**`MAX_REQUEST_TIMEOUT_SECONDS`** · `src/lib/threads/thread_secrets.py:32` · constant · ×1 files · ×1 uses

```python
MAX_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-OutcomeState"></a>

**`OutcomeState`** · `src/lib/threads/thread_secrets.py:41` · constant · ×1 files · ×1 uses

```python
OutcomeState
```

<a id="interface-SecretHandleUnusable"></a>

**`SecretHandleUnusable`** · `src/lib/threads/thread_secrets.py:48-49` · class · ×1 files · ×1 uses

```python
class SecretHandleUnusable(SecretRequestNotFound)
```

The request holds no reference to fetch: still open, declined, or answered with a value.

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/lib/threads/thread_secrets.py:61-69` · class · ×1 files · ×1 uses

```python
class SecretRequest
```

An open request as the browser gets it: never give it the reference or the value.

<a id="interface-fetch_reference"></a>

**`fetch_reference`** · `src/lib/threads/thread_secrets.py:237-243` · function · ×1 files · ×1 uses

```python
def fetch_reference(reference: str) -> str
```

The value behind `bw://<item>/<field>` or `op://<vault>/<item>/<field>`, fetched from its password manager now.

<a id="interface-ABANDONED_AFTER_SECONDS"></a>

**`ABANDONED_AFTER_SECONDS`** · `src/lib/threads/thread_secrets.py:34` · constant · ×0 files · ×0 uses

```python
ABANDONED_AFTER_SECONDS
```

<a id="interface-BITWARDEN_LOGIN_FIELDS"></a>

**`BITWARDEN_LOGIN_FIELDS`** · `src/lib/threads/thread_secrets.py:37` · constant · ×0 files · ×0 uses

```python
BITWARDEN_LOGIN_FIELDS
```

<a id="interface-BITWARDEN_REFERENCE"></a>

**`BITWARDEN_REFERENCE`** · `src/lib/threads/thread_secrets.py:35` · constant · ×0 files · ×0 uses

```python
BITWARDEN_REFERENCE
```

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/lib/threads/thread_secrets.py:30` · constant · ×0 files · ×0 uses

```python
CHANNEL
```

<a id="interface-CLI_TIMEOUT_SECONDS"></a>

**`CLI_TIMEOUT_SECONDS`** · `src/lib/threads/thread_secrets.py:31` · constant · ×0 files · ×0 uses

```python
CLI_TIMEOUT_SECONDS
```

<a id="interface-ONE_PASSWORD_REFERENCE"></a>

**`ONE_PASSWORD_REFERENCE`** · `src/lib/threads/thread_secrets.py:36` · constant · ×0 files · ×0 uses

```python
ONE_PASSWORD_REFERENCE
```

<a id="interface-RequestState"></a>

**`RequestState`** · `src/lib/threads/thread_secrets.py:39` · constant · ×0 files · ×0 uses

```python
RequestState
```

<a id="interface-SecretRequestOutcome"></a>

**`SecretRequestOutcome`** · `src/lib/threads/thread_secrets.py:73-75` · class · ×0 files · ×0 uses

```python
class SecretRequestOutcome
```

<a id="interface-SecretUnresolvable"></a>

**`SecretUnresolvable`** · `src/lib/threads/thread_secrets.py:56-57` · class · ×0 files · ×0 uses

```python
class SecretUnresolvable(SecretReferenceRefused)
```

The CLI could not fetch the reference's value (locked, signed out, missing item or field, not installed).

<a id="interface-SettledState"></a>

**`SettledState`** · `src/lib/threads/thread_secrets.py:40` · constant · ×0 files · ×0 uses

```python
SettledState
```
