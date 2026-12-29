# `packages/agent-factory/src/pool/app-claims.ts`

Lets an agent claim, use and release a running copy of the app it works on, from the repository's app pool.

A repository can declare in its factory.yaml a command that keeps a pool of warm app instances. This file runs that command on behalf of the folder an agent works in, remembers which app the folder has, and gives it back together with its browser when the folder is freed. It also makes an agent's app and browser calls take turns, so that a browser call sent right after a claim reaches the claimed app.

Consumes:
- The `app_slots` command of the folder's own factory.yaml: takes claim, refresh, visit or release, answers one JSON line last on stdout, exits non-zero with the reason in its output
- The agent-browser program, one browser session per claim
- The first-come-first-served queue of `memory-store/slot-pool`, whose waiters and holders are dropped when their process dies

Provides:
- At most one app per folder; claiming another app while one is held is refused
- A release that does nothing and starts no process for a folder without a claim
- The app's URL, browser session and screenshot folder for the browser tool
- The pool's links to the app's sample content, passed on with a claim or refresh
- Turns per folder for the `app` and `browser` tools: a call waits up to 10 minutes for the earlier ones, then is refused with the hint that one still runs

Invariants:
- The claim file is written before the pool is asked, so a claim whose caller dies is still released with the folder
- A release takes the claim file away before it asks the pool and touches only what that claim owns (holder, browser session, screenshots), so a claim made meanwhile survives the release's end
- Each claim has its own holder id (folder plus a random id): the pool's answer is kept only while that holder is still the one on file
- The pool command runs in the main checkout while the apps come from the claimant's factory.yaml, so one version of the pool code serves every branch

State:
- One JSON file per claiming folder under `<factory home>/app-claims/`, named by a hash of the folder path
- A screenshots folder per claim beside it, removed by the release
- A `<hash>-turns` folder per folder beside it with the queue of its app and browser calls

Facts:
- The pool runs from the main checkout and the factory from its release, so either may be older: `links` is optional in the pool's answer
- Freeing an agent's folder (`pi-slots.ts`) calls the release without a turn: waiting for one would keep the folder until a running claim ends, instead of ending that claim
- The tool server's own call order gives up on a running call after 60 s, less than a cold claim takes: the turns here cover the rest
- After a release that failed or died midway the folder has no claim: the pool is relied on to take the app back by itself
- A visit asks the pool again only when the last check is 5 minutes old, well below the pool's 30 minute expiry
- A claim may take up to 8 minutes, to cover a cold start and the pool's own wait for memory and CPU
- The list of apps shows agents each app's name and description

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](pi-slots.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`releaseApps`](#interface-releaseApps) | function | ×2 | ×2 | Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a… | `packages/agent-factory/src/pool/app-claims.ts:147-157` |
| [`AGENT_BROWSER`](#interface-AGENT_BROWSER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/app-claims.ts:30` |
| [`appLines`](#interface-appLines) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/app-claims.ts:65-67` |
| [`appSlotsOf`](#interface-appSlotsOf) | function | ×1 | ×2 | The apps `folder`'s `factory.yaml` declares; undefined without any. Throws on a file that does not parse. | `packages/agent-factory/src/pool/app-claims.ts:60-63` |
| [`closeBrowser`](#interface-closeBrowser) | function | ×1 | ×1 | Closes the browser of `session`; agent-browser exits 0 also when none runs. | `packages/agent-factory/src/pool/app-claims.ts:160-163` |
| [`inFolderTurn`](#interface-inFolderTurn) | function | ×1 | ×3 | Runs `call` once the earlier app and browser calls of `folder` ended, first come, first served; refused when they take… | `packages/agent-factory/src/pool/app-claims.ts:102-112` |
| [`serveApp`](#interface-serveApp) | function | ×1 | ×2 | Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time. | `packages/agent-factory/src/pool/app-claims.ts:121-133` |
| [`visitedApp`](#interface-visitedApp) | function | ×1 | ×1 | The app `folder` has for its browser, null without one. Refused once the pool took it back. | `packages/agent-factory/src/pool/app-claims.ts:136-144` |
| [`AppClaim`](#interface-AppClaim) | interface | ×0 | ×0 | The app a folder has: `holder` names it to the pool, `session` its browser's, `screenshots` where that puts them. | `packages/agent-factory/src/pool/app-claims.ts:41-50` |

<a id="interface-releaseApps"></a>

**`releaseApps`** · `packages/agent-factory/src/pool/app-claims.ts:147-157` · function · ×2 files · ×2 uses

```ts
export async function releaseApps(exec: Exec, folder: string): Promise<boolean>
```

Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a failure the folder has nothing either: the pool takes the app back by itself.

<a id="interface-AGENT_BROWSER"></a>

**`AGENT_BROWSER`** · `packages/agent-factory/src/pool/app-claims.ts:30` · constant · ×1 files · ×1 uses

```ts
export const AGENT_BROWSER
```

<a id="interface-appLines"></a>

**`appLines`** · `packages/agent-factory/src/pool/app-claims.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function appLines(slots: AppSlots | undefined): string[]
```

<a id="interface-appSlotsOf"></a>

**`appSlotsOf`** · `packages/agent-factory/src/pool/app-claims.ts:60-63` · function · ×1 files · ×2 uses

```ts
export function appSlotsOf(folder: string): AppSlots | undefined
```

The apps `folder`'s `factory.yaml` declares; undefined without any. Throws on a file that does not parse.

<a id="interface-closeBrowser"></a>

**`closeBrowser`** · `packages/agent-factory/src/pool/app-claims.ts:160-163` · function · ×1 files · ×1 uses

```ts
export async function closeBrowser(exec: Exec, session: string): Promise<void>
```

Closes the browser of `session`; agent-browser exits 0 also when none runs.

<a id="interface-inFolderTurn"></a>

**`inFolderTurn`** · `packages/agent-factory/src/pool/app-claims.ts:102-112` · function · ×1 files · ×3 uses

```ts
export async function inFolderTurn<Result>(folder: string, signal: AbortSignal, call: () => Promise<Result>): Promise<Result>
```

Runs `call` once the earlier app and browser calls of `folder` ended, first come, first served; refused when they take too long or `signal` aborts the wait.

<a id="interface-serveApp"></a>

**`serveApp`** · `packages/agent-factory/src/pool/app-claims.ts:121-133` · function · ×1 files · ×2 uses

```ts
export async function serveApp(exec: Exec, folder: string, action: "claim" | "refresh", app: string): Promise<Served>
```

Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time.

<a id="interface-visitedApp"></a>

**`visitedApp`** · `packages/agent-factory/src/pool/app-claims.ts:136-144` · function · ×1 files · ×1 uses

```ts
export async function visitedApp(exec: Exec, folder: string): Promise<AppClaim | null>
```

The app `folder` has for its browser, null without one. Refused once the pool took it back.

<a id="interface-AppClaim"></a>

**`AppClaim`** · `packages/agent-factory/src/pool/app-claims.ts:41-50` · interface · ×0 files · ×0 uses

```ts
export interface AppClaim
```

The app a folder has: `holder` names it to the pool, `session` its browser's, `screenshots` where that puts them.
