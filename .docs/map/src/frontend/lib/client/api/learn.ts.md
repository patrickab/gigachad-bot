# `src/frontend/lib/client/api/learn.ts`

Learn session routes (`backend/routes/learn.py`).

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnDeleteMode`](#interface-LearnDeleteMode) | type | ×1 | ×2 | How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces")… | `src/frontend/lib/client/api/learn.ts:24` |
| [`assignLearnSession`](#interface-assignLearnSession) | function | ×1 | ×1 | Group a learn session under `projectSlug` (out of any other project), or under none. | `src/frontend/lib/client/api/learn.ts:13-15` |
| [`deleteLearnSession`](#interface-deleteLearnSession) | function | ×1 | ×1 | Delete a learn session in LearnHarness and drop it from its project. | `src/frontend/lib/client/api/learn.ts:27-29` |
| [`exportLearnSession`](#interface-exportLearnSession) | function | ×1 | ×1 | A learn session as LearnHarness exports it: one Markdown document and the file name it suggests. | `src/frontend/lib/client/api/learn.ts:32-35` |
| [`fetchLearnSessions`](#interface-fetchLearnSessions) | function | ×1 | ×1 | Every learn session with the project it is grouped under. Host-access logins only. | `src/frontend/lib/client/api/learn.ts:8-10` |
| [`renameLearnSession`](#interface-renameLearnSession) | function | ×1 | ×1 | Rename a learn session in LearnHarness, resolving to the title it stored. | `src/frontend/lib/client/api/learn.ts:18-21` |

<a id="interface-LearnDeleteMode"></a>

**`LearnDeleteMode`** · `src/frontend/lib/client/api/learn.ts:24` · type · ×1 files · ×2 uses

```ts
export type LearnDeleteMode
```

How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces") goes too.

<a id="interface-assignLearnSession"></a>

**`assignLearnSession`** · `src/frontend/lib/client/api/learn.ts:13-15` · function · ×1 files · ×1 uses

```ts
export async function assignLearnSession(sessionId: string, projectSlug: string | null): Promise<void>
```

Group a learn session under `projectSlug` (out of any other project), or under none.

<a id="interface-deleteLearnSession"></a>

**`deleteLearnSession`** · `src/frontend/lib/client/api/learn.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteLearnSession(sessionId: string, mode: LearnDeleteMode = "preserve-graph"): Promise<void>
```

Delete a learn session in LearnHarness and drop it from its project.

<a id="interface-exportLearnSession"></a>

**`exportLearnSession`** · `src/frontend/lib/client/api/learn.ts:32-35` · function · ×1 files · ×1 uses

```ts
export async function exportLearnSession(sessionId: string): Promise<{ filename: string; markdown: string }>
```

A learn session as LearnHarness exports it: one Markdown document and the file name it suggests.

<a id="interface-fetchLearnSessions"></a>

**`fetchLearnSessions`** · `src/frontend/lib/client/api/learn.ts:8-10` · function · ×1 files · ×1 uses

```ts
export async function fetchLearnSessions(signal?: AbortSignal): Promise<LearnSession[]>
```

Every learn session with the project it is grouped under. Host-access logins only.

<a id="interface-renameLearnSession"></a>

**`renameLearnSession`** · `src/frontend/lib/client/api/learn.ts:18-21` · function · ×1 files · ×1 uses

```ts
export async function renameLearnSession(sessionId: string, title: string): Promise<string>
```

Rename a learn session in LearnHarness, resolving to the title it stored.
