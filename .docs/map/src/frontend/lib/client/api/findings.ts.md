# `src/frontend/lib/client/api/findings.ts`

The findings of a repository's explorations through the backend relay `/api/pi/findings*`, read only.

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listExplorations`](#interface-listExplorations) | function | ×1 | ×1 | The paths of the explorations kept for the repository at folder `repo`, the last changed first; with `sessions` only… | `src/frontend/lib/client/api/findings.ts:5-8` |
| [`loadFindingsOverview`](#interface-loadFindingsOverview) | function | ×1 | ×1 | The findings of the exploration at `path` as Markdown, with `sessions` only those these recorded. | `src/frontend/lib/client/api/findings.ts:11-14` |

<a id="interface-listExplorations"></a>

**`listExplorations`** · `src/frontend/lib/client/api/findings.ts:5-8` · function · ×1 files · ×1 uses

```ts
export async function listExplorations(repo: string, sessions: readonly string[] = []): Promise<string[]>
```

The paths of the explorations kept for the repository at folder `repo`, the last changed first; with `sessions` only those holding a finding these agent sessions recorded.

<a id="interface-loadFindingsOverview"></a>

**`loadFindingsOverview`** · `src/frontend/lib/client/api/findings.ts:11-14` · function · ×1 files · ×1 uses

```ts
export async function loadFindingsOverview(path: string, sessions: readonly string[] = []): Promise<string>
```

The findings of the exploration at `path` as Markdown, with `sessions` only those these recorded.
