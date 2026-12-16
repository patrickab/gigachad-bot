# `pi-host/src/host/local/search.ts`

Full-text search over this machine's live session transcripts (M24).

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/host/entries.ts`](../entries.ts.md)
- [`pi-host/src/host/index.ts`](../index.ts.md)
- [`pi-host/src/host/local/query.ts`](query.ts.md)
- [`pi-host/src/json.ts`](../../json.ts.md)

## Imported by

- [`pi-host/src/host/local/delete-turn.ts`](delete-turn.ts.md)
- [`pi-host/src/host/local/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`forgetTranscript`](#interface-forgetTranscript) | function | ×1 | ×1 | Drop a session file's cached transcript (a rewrite must not leave the old text in memory). | `pi-host/src/host/local/search.ts:61-63` |
| [`searchSessions`](#interface-searchSessions) | function | ×1 | ×1 | `sessions` (newest first) matching `rawQuery`, best score first and newest first among equal scores. | `pi-host/src/host/local/search.ts:247-270` |
| [`sessionMatches`](#interface-sessionMatches) | function | ×1 | ×1 | The session file's best `limit` hits for `rawQuery` (addressed by entry id and ordinal), undefined when the file is… | `pi-host/src/host/local/search.ts:239-244` |

<a id="interface-forgetTranscript"></a>

**`forgetTranscript`** · `pi-host/src/host/local/search.ts:61-63` · function · ×1 files · ×1 uses

```ts
export function forgetTranscript(sessionPath: string): void
```

Drop a session file's cached transcript (a rewrite must not leave the old text in memory).

<a id="interface-searchSessions"></a>

**`searchSessions`** · `pi-host/src/host/local/search.ts:247-270` · function · ×1 files · ×1 uses

```ts
export async function searchSessions(rawQuery: string, limit: number, sessions: SessionMeta[]): Promise<SearchMatch[]>
```

`sessions` (newest first) matching `rawQuery`, best score first and newest first among equal scores.

<a id="interface-sessionMatches"></a>

**`sessionMatches`** · `pi-host/src/host/local/search.ts:239-244` · function · ×1 files · ×1 uses

```ts
export async function sessionMatches(sessionPath: string, rawQuery: string, limit: number): Promise<SessionMatchPage | undefined>
```

The session file's best `limit` hits for `rawQuery` (addressed by entry id and ordinal), undefined when the file is unreadable.
