# `src/backend/routes/logins.py`

HTTP API for signing in to and out of everything that needs a login, through genai-host.

A sign-in is a flow under `/api/logins`: the page starts it, polls it, answers its questions or cancels it.

Consumes:
- genai-host's login calls
- `lib.machine_sync.login_sync`, which records a sign-out of a model provider shared between the user's machines

Provides:
- Listing logins, the sign-in flow and sign-out

Invariants:
- Every route needs host access
- An answered value is a secret: it is kept out of the model's repr, and the router's `UnquotedRoute` is there for it
- Signing out of a synced provider runs inside `login_sync.signing_out`, and unreadable logins answer 503

Facts:
- Only logins of kind `provider` named in `login_sync.PROVIDERS` are recorded for sync; the login id is `kind:name`
- The sign-out route is synchronous and calls genai-host through `from_thread`

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/machine_sync/login_sync.py`](../../lib/machine_sync/login_sync.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)
- [`src/lib/model_access/generated_models.py`](../../lib/model_access/generated_models.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SignInAnswer`](#interface-SignInAnswer) | class | ×0 | ×0 |  | `src/backend/routes/logins.py:32-34` |
| [`SignInRequest`](#interface-SignInRequest) | class | ×0 | ×0 |  | `src/backend/routes/logins.py:27-29` |
| [`SignOutRequest`](#interface-SignOutRequest) | class | ×0 | ×0 |  | `src/backend/routes/logins.py:37-38` |
| [`delete_sign_in`](#interface-delete_sign_in) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:62-63` |
| [`get_logins`](#interface-get_logins) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:42-43` |
| [`get_sign_in`](#interface-get_sign_in) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:52-53` |
| [`post_sign_in`](#interface-post_sign_in) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:47-48` |
| [`post_sign_in_answer`](#interface-post_sign_in_answer) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:57-58` |
| [`post_sign_out`](#interface-post_sign_out) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:67-72` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/logins.py:19-24` |

<a id="interface-SignInAnswer"></a>

**`SignInAnswer`** · `src/backend/routes/logins.py:32-34` · class · ×0 files · ×0 uses

```python
class SignInAnswer(BaseModel)
```

<a id="interface-SignInRequest"></a>

**`SignInRequest`** · `src/backend/routes/logins.py:27-29` · class · ×0 files · ×0 uses

```python
class SignInRequest(BaseModel)
```

<a id="interface-SignOutRequest"></a>

**`SignOutRequest`** · `src/backend/routes/logins.py:37-38` · class · ×0 files · ×0 uses

```python
class SignOutRequest(BaseModel)
```

<a id="interface-delete_sign_in"></a>

**`delete_sign_in`** · `src/backend/routes/logins.py:62-63` · function · ×0 files · ×0 uses

```python
async def delete_sign_in(flow: str) -> None
```

<a id="interface-get_logins"></a>

**`get_logins`** · `src/backend/routes/logins.py:42-43` · function · ×0 files · ×0 uses

```python
async def get_logins(kind: str | None = None) -> list[Login]
```

<a id="interface-get_sign_in"></a>

**`get_sign_in`** · `src/backend/routes/logins.py:52-53` · function · ×0 files · ×0 uses

```python
async def get_sign_in(flow: str) -> SignInFlow
```

<a id="interface-post_sign_in"></a>

**`post_sign_in`** · `src/backend/routes/logins.py:47-48` · function · ×0 files · ×0 uses

```python
async def post_sign_in(body: SignInRequest) -> SignInFlow
```

<a id="interface-post_sign_in_answer"></a>

**`post_sign_in_answer`** · `src/backend/routes/logins.py:57-58` · function · ×0 files · ×0 uses

```python
async def post_sign_in_answer(flow: str, body: SignInAnswer) -> SignInFlow
```

<a id="interface-post_sign_out"></a>

**`post_sign_out`** · `src/backend/routes/logins.py:67-72` · function · ×0 files · ×0 uses

```python
def post_sign_out(body: SignOutRequest) -> None
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/logins.py:19-24` · constant · ×0 files · ×0 uses

```python
router
```
