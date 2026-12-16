# `src/frontend/lib/backend/api/learn.ts`

Learn session routes.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnDeleteMode`](#interface-LearnDeleteMode) | type | ×1 | ×2 | How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces")… | `src/frontend/lib/backend/api/learn.ts:22` |
| [`assignLearnSession`](#interface-assignLearnSession) | function | ×1 | ×1 | Group a learn session under `projectSlug` (out of any other project), or under none. | `src/frontend/lib/backend/api/learn.ts:12-14` |
| [`deleteLearnSession`](#interface-deleteLearnSession) | function | ×1 | ×1 | Delete a learn session in LearnHarness and drop it from its project. | `src/frontend/lib/backend/api/learn.ts:25-27` |
| [`exportLearnSession`](#interface-exportLearnSession) | function | ×1 | ×1 | A learn session as LearnHarness exports it: one Markdown document and the file name it suggests. | `src/frontend/lib/backend/api/learn.ts:30-32` |
| [`fetchLearnSessions`](#interface-fetchLearnSessions) | function | ×1 | ×1 | Every learn session with the project it is grouped under. Host-access logins only. | `src/frontend/lib/backend/api/learn.ts:7-9` |
| [`renameLearnSession`](#interface-renameLearnSession) | function | ×1 | ×1 | Rename a learn session in LearnHarness, resolving to the title it stored. | `src/frontend/lib/backend/api/learn.ts:17-19` |

<a id="interface-LearnDeleteMode"></a>

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/learn.ts:22` · type · ×1 files · ×2 uses

```ts
export type LearnDeleteMode
```

How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces") goes too.

<a id="interface-assignLearnSession"></a>

**`assignLearnSession`** · `src/frontend/lib/backend/api/learn.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function assignLearnSession(sessionId: string, projectSlug: string | null): Promise<void>
```

Group a learn session under `projectSlug` (out of any other project), or under none.

<a id="interface-deleteLearnSession"></a>

**`deleteLearnSession`** · `src/frontend/lib/backend/api/learn.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function deleteLearnSession(sessionId: string, mode: LearnDeleteMode = "preserve-graph"): Promise<void>
```

Delete a learn session in LearnHarness and drop it from its project.

<a id="interface-exportLearnSession"></a>

**`exportLearnSession`** · `src/frontend/lib/backend/api/learn.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function exportLearnSession(sessionId: string): Promise<{ filename: string; markdown: string }>
```

A learn session as LearnHarness exports it: one Markdown document and the file name it suggests.

<a id="interface-fetchLearnSessions"></a>

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/learn.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function fetchLearnSessions(signal?: AbortSignal): Promise<LearnSession[]>
```

Every learn session with the project it is grouped under. Host-access logins only.

<a id="interface-renameLearnSession"></a>

**`renameLearnSession`** · `src/frontend/lib/backend/api/learn.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function renameLearnSession(sessionId: string, title: string): Promise<string>
```

Rename a learn session in LearnHarness, resolving to the title it stored.
