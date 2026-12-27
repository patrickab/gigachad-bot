# `src/backend/routes/logins.py`

`/api/logins`: signing in to everything that needs a login (contract sign-in). Host access only.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/machine_sync/login_sync.py`](../../lib/machine_sync/login_sync.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SignInAnswer`](#interface-SignInAnswer) | class | ×0 | ×0 |  | `src/backend/routes/logins.py:34-36` |
| [`SignInRequest`](#interface-SignInRequest) | class | ×0 | ×0 |  | `src/backend/routes/logins.py:29-31` |
| [`SignOutRequest`](#interface-SignOutRequest) | class | ×0 | ×0 |  | `src/backend/routes/logins.py:39-40` |
| [`delete_sign_in`](#interface-delete_sign_in) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:64-65` |
| [`get_logins`](#interface-get_logins) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:44-45` |
| [`get_sign_in`](#interface-get_sign_in) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:54-55` |
| [`post_sign_in`](#interface-post_sign_in) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:49-50` |
| [`post_sign_in_answer`](#interface-post_sign_in_answer) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:59-60` |
| [`post_sign_out`](#interface-post_sign_out) | function | ×0 | ×0 |  | `src/backend/routes/logins.py:69-74` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/logins.py:24-26` |

<a id="interface-SignInAnswer"></a>

**`SignInAnswer`** · `src/backend/routes/logins.py:34-36` · class · ×0 files · ×0 uses

```python
class SignInAnswer(BaseModel)
```

<a id="interface-SignInRequest"></a>

**`SignInRequest`** · `src/backend/routes/logins.py:29-31` · class · ×0 files · ×0 uses

```python
class SignInRequest(BaseModel)
```

<a id="interface-SignOutRequest"></a>

**`SignOutRequest`** · `src/backend/routes/logins.py:39-40` · class · ×0 files · ×0 uses

```python
class SignOutRequest(BaseModel)
```

<a id="interface-delete_sign_in"></a>

**`delete_sign_in`** · `src/backend/routes/logins.py:64-65` · function · ×0 files · ×0 uses

```python
async def delete_sign_in(flow: str) -> None
```

<a id="interface-get_logins"></a>

**`get_logins`** · `src/backend/routes/logins.py:44-45` · function · ×0 files · ×0 uses

```python
async def get_logins(kind: str | None = None) -> list[Login]
```

<a id="interface-get_sign_in"></a>

**`get_sign_in`** · `src/backend/routes/logins.py:54-55` · function · ×0 files · ×0 uses

```python
async def get_sign_in(flow: str) -> SignInFlow
```

<a id="interface-post_sign_in"></a>

**`post_sign_in`** · `src/backend/routes/logins.py:49-50` · function · ×0 files · ×0 uses

```python
async def post_sign_in(body: SignInRequest) -> SignInFlow
```

<a id="interface-post_sign_in_answer"></a>

**`post_sign_in_answer`** · `src/backend/routes/logins.py:59-60` · function · ×0 files · ×0 uses

```python
async def post_sign_in_answer(flow: str, body: SignInAnswer) -> SignInFlow
```

<a id="interface-post_sign_out"></a>

**`post_sign_out`** · `src/backend/routes/logins.py:69-74` · function · ×0 files · ×0 uses

```python
def post_sign_out(body: SignOutRequest) -> None
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/logins.py:24-26` · constant · ×0 files · ×0 uses

```python
router
```
