# `packages/agent-factory/src/pool/app-claims.ts`

The apps agents claim (contract app-slots): the factory's side of the pool that `factory.yaml`'s `app_slots` command…

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](pi-slots.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`releaseApps`](#interface-releaseApps) | function | ×2 | ×2 | Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a… | `packages/agent-factory/src/pool/app-claims.ts:111-122` |
| [`AGENT_BROWSER`](#interface-AGENT_BROWSER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/app-claims.ts:25` |
| [`appLines`](#interface-appLines) | function | ×1 | ×2 |  | `packages/agent-factory/src/pool/app-claims.ts:55-57` |
| [`appSlotsOf`](#interface-appSlotsOf) | function | ×1 | ×3 | The apps `folder`'s `factory.yaml` declares; undefined without any. Throws on a file that does not parse. | `packages/agent-factory/src/pool/app-claims.ts:50-53` |
| [`closeBrowser`](#interface-closeBrowser) | function | ×1 | ×1 | Closes the browser of `session`; agent-browser exits 0 also when none runs. | `packages/agent-factory/src/pool/app-claims.ts:125-128` |
| [`serveApp`](#interface-serveApp) | function | ×1 | ×1 | Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time. | `packages/agent-factory/src/pool/app-claims.ts:82-97` |
| [`visitedApp`](#interface-visitedApp) | function | ×1 | ×1 | The app `folder` has for its browser, null without one. Refused once the pool took it back. | `packages/agent-factory/src/pool/app-claims.ts:100-108` |
| [`AppClaim`](#interface-AppClaim) | interface | ×0 | ×0 | The app a folder has: `holder` names it to the pool, `session` its browser's, `screenshots` where that puts them. | `packages/agent-factory/src/pool/app-claims.ts:33-42` |

<a id="interface-releaseApps"></a>

**`releaseApps`** · `packages/agent-factory/src/pool/app-claims.ts:111-122` · function · ×2 files · ×2 uses

```ts
export async function releaseApps(exec: Exec, folder: string): Promise<boolean>
```

Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a failure the folder has nothing either: the pool takes the app back by itself.

<a id="interface-AGENT_BROWSER"></a>

**`AGENT_BROWSER`** · `packages/agent-factory/src/pool/app-claims.ts:25` · constant · ×1 files · ×1 uses

```ts
export const AGENT_BROWSER
```

<a id="interface-appLines"></a>

**`appLines`** · `packages/agent-factory/src/pool/app-claims.ts:55-57` · function · ×1 files · ×2 uses

```ts
export function appLines(slots: AppSlots | undefined): string[]
```

<a id="interface-appSlotsOf"></a>

**`appSlotsOf`** · `packages/agent-factory/src/pool/app-claims.ts:50-53` · function · ×1 files · ×3 uses

```ts
export function appSlotsOf(folder: string): AppSlots | undefined
```

The apps `folder`'s `factory.yaml` declares; undefined without any. Throws on a file that does not parse.

<a id="interface-closeBrowser"></a>

**`closeBrowser`** · `packages/agent-factory/src/pool/app-claims.ts:125-128` · function · ×1 files · ×1 uses

```ts
export async function closeBrowser(exec: Exec, session: string): Promise<void>
```

Closes the browser of `session`; agent-browser exits 0 also when none runs.

<a id="interface-serveApp"></a>

**`serveApp`** · `packages/agent-factory/src/pool/app-claims.ts:82-97` · function · ×1 files · ×1 uses

```ts
export async function serveApp(exec: Exec, folder: string, action: "claim" | "refresh", app: string): Promise<Served>
```

Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time.

<a id="interface-visitedApp"></a>

**`visitedApp`** · `packages/agent-factory/src/pool/app-claims.ts:100-108` · function · ×1 files · ×1 uses

```ts
export async function visitedApp(exec: Exec, folder: string): Promise<AppClaim | null>
```

The app `folder` has for its browser, null without one. Refused once the pool took it back.

<a id="interface-AppClaim"></a>

**`AppClaim`** · `packages/agent-factory/src/pool/app-claims.ts:33-42` · interface · ×0 files · ×0 uses

```ts
export interface AppClaim
```

The app a folder has: `holder` names it to the pool, `session` its browser's, `screenshots` where that puts them.
