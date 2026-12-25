# `src/frontend/lib/fuzzy.ts`

Fuzzy matching and ranking for the file pickers: scores how well a name or path fits typed letters

Provides:
- A score, or null when the typed letters do not appear in order; higher is better
- Path scoring that ranks a match in the file name above the same match spread over folders
- Items filtered and sorted best first

Facts:
- Each letter takes its first possible position, so the score is not always that of the best alignment
- An empty query matches everything, with shorter texts first

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/paths.ts`](paths.ts.md)

## Imported by

- [`src/frontend/features/editor/FileViewer.tsx`](../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../features/pi/composerInput.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`rankByScore`](#interface-rankByScore) | function | ×5 | ×5 | The `items` `score` matches, best first. | `src/frontend/lib/fuzzy.ts:39-45` |
| [`fuzzyPathScore`](#interface-fuzzyPathScore) | function | ×4 | ×4 | Score of `path` for `query`: a match in `name`, its last segment by default, outranks the same match spread over the… | `src/frontend/lib/fuzzy.ts:32-36` |
| [`fuzzyScore`](#interface-fuzzyScore) | function | ×2 | ×2 | Subsequence fuzzy scorer shared by the file pickers. Returns `null` when the query is not a subsequence of the text;… | `src/frontend/lib/fuzzy.ts:9-29` |

<a id="interface-rankByScore"></a>

**`rankByScore`** · `src/frontend/lib/fuzzy.ts:39-45` · function · ×5 files · ×5 uses

```ts
export function rankByScore<T>(items: readonly T[], score: (item: T) => number | null): T[]
```

The `items` `score` matches, best first.

<a id="interface-fuzzyPathScore"></a>

**`fuzzyPathScore`** · `src/frontend/lib/fuzzy.ts:32-36` · function · ×4 files · ×4 uses

```ts
export function fuzzyPathScore(path: string, query: string, name: string = baseName(path)): number | null
```

Score of `path` for `query`: a match in `name`, its last segment by default, outranks the same match spread over the folders.

<a id="interface-fuzzyScore"></a>

**`fuzzyScore`** · `src/frontend/lib/fuzzy.ts:9-29` · function · ×2 files · ×2 uses

```ts
export function fuzzyScore(text: string, query: string): number | null
```

Subsequence fuzzy scorer shared by the file pickers. Returns `null` when the
query is not a subsequence of the text; higher scores rank better. Adjacent
matches and word-boundary hits (after `/`, space, `-`, `_`) are rewarded, and
longer texts are mildly penalised so tighter matches float to the top.
