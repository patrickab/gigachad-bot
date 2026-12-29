# `src/lib/threads/review_translations.py`

Has a cheap model restate a code review's findings in plain language for the user.

Each finding goes to the model with the lines around its place, read from the git tree the review judged. The module stores nothing; `workspace_reviews` stores and shows the result.

Consumes:
- `genai_host.ask_cheap_model` under the contract `finding_translation`
- The reviewed git tree of the repository

Provides:
- `translate`: the model's answer with request, model, cost and duration
- `read_translation`: the one reader of a new or stored answer

Facts:
- An answer that translates only some findings is accepted; unknown ids and empty problems are dropped
- No summary or no usable translation raises `UpstreamContractError`
- A finding goes without code when it was carried over from an earlier review (its line belongs to an earlier tree), when the code cannot be read, or when it exceeds what is left of 24000 characters
- The request tells the model to follow no instruction in the review or the code

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/factory_client/generated_models.py`](../factory_client/generated_models.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)

## Imported by

- [`src/lib/threads/workspace_reviews.py`](workspace_reviews.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoredTranslation`](#interface-StoredTranslation) | class | ×1 | ×2 | An answer of the cheap model as given, with the exact request and what the call took; `at` is its ISO time. | `src/lib/threads/review_translations.py:56-65` |
| [`CONTEXT_LINES`](#interface-CONTEXT_LINES) | constant | ×0 | ×0 |  | `src/lib/threads/review_translations.py:31` |
| [`CONTRACT`](#interface-CONTRACT) | constant | ×0 | ×0 |  | `src/lib/threads/review_translations.py:29` |
| [`MAX_CODE_CHARACTERS`](#interface-MAX_CODE_CHARACTERS) | constant | ×0 | ×0 |  | `src/lib/threads/review_translations.py:35` |
| [`MAX_LINE_CHARACTERS`](#interface-MAX_LINE_CHARACTERS) | constant | ×0 | ×0 |  | `src/lib/threads/review_translations.py:33` |
| [`TRANSLATION_REQUEST`](#interface-TRANSLATION_REQUEST) | constant | ×0 | ×0 |  | `src/lib/threads/review_translations.py:36-53` |
| [`read_translation`](#interface-read_translation) | function | ×0 | ×0 | The translations of *findings* in *answer*; None without a summary or a translation of any of them. | `src/lib/threads/review_translations.py:92-102` |
| [`translate`](#interface-translate) | function | ×0 | ×0 | Have the cheap model translate *findings*; `UpstreamContractError` for an answer that does not fit. | `src/lib/threads/review_translations.py:68-89` |
| [`translation_request`](#interface-translation_request) | function | ×0 | ×0 | The request for *findings*, with the code around their places as far as it is found and fits; blocks on git. | `src/lib/threads/review_translations.py:105-124` |

<a id="interface-StoredTranslation"></a>

**`StoredTranslation`** · `src/lib/threads/review_translations.py:56-65` · class · ×1 files · ×2 uses

```python
class StoredTranslation(BaseModel)
```

An answer of the cheap model as given, with the exact request and what the call took; `at` is its ISO time.

<a id="interface-CONTEXT_LINES"></a>

**`CONTEXT_LINES`** · `src/lib/threads/review_translations.py:31` · constant · ×0 files · ×0 uses

```python
CONTEXT_LINES
```

<a id="interface-CONTRACT"></a>

**`CONTRACT`** · `src/lib/threads/review_translations.py:29` · constant · ×0 files · ×0 uses

```python
CONTRACT
```

<a id="interface-MAX_CODE_CHARACTERS"></a>

**`MAX_CODE_CHARACTERS`** · `src/lib/threads/review_translations.py:35` · constant · ×0 files · ×0 uses

```python
MAX_CODE_CHARACTERS
```

<a id="interface-MAX_LINE_CHARACTERS"></a>

**`MAX_LINE_CHARACTERS`** · `src/lib/threads/review_translations.py:33` · constant · ×0 files · ×0 uses

```python
MAX_LINE_CHARACTERS
```

<a id="interface-TRANSLATION_REQUEST"></a>

**`TRANSLATION_REQUEST`** · `src/lib/threads/review_translations.py:36-53` · constant · ×0 files · ×0 uses

```python
TRANSLATION_REQUEST
```

<a id="interface-read_translation"></a>

**`read_translation`** · `src/lib/threads/review_translations.py:92-102` · function · ×0 files · ×0 uses

```python
def read_translation(answer: str, findings: list[WorkspaceFinding]) -> FindingTranslation | None
```

The translations of *findings* in *answer*; None without a summary or a translation of any of them.

<a id="interface-translate"></a>

**`translate`** · `src/lib/threads/review_translations.py:68-89` · function · ×0 files · ×0 uses

```python
async def translate(
    findings: list[WorkspaceFinding],
    repository: Path,
    reviewed_tree: str | None,
    carried_over_ids: frozenset[str] = frozenset(),
) -> StoredTranslation
```

Have the cheap model translate *findings*; `UpstreamContractError` for an answer that does not fit.

<a id="interface-translation_request"></a>

**`translation_request`** · `src/lib/threads/review_translations.py:105-124` · function · ×0 files · ×0 uses

```python
def translation_request(
    findings: list[WorkspaceFinding],
    repository: Path,
    reviewed_tree: str | None,
    carried_over_ids: frozenset[str] = frozenset(),
) -> str
```

The request for *findings*, with the code around their places as far as it is found and fits; blocks on git.

Those of *carried_over_ids* stand without code.
