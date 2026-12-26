# `packages/agent-factory/src/task/review-browser.ts`

Runs the reviewer's browser commands, confined to the preview of the change under review.

A reviewer can look at the running preview of a change through a `browser` tool. Each tool call becomes one agent-browser command here, after checks that keep it on the preview's address and away from flags that would escape it. Agents that claimed an app use the same path for their browser calls.

Consumes:
- Per-review values set by the factory: preview URL, browser session name, screenshot directory
- The agent-browser command line program
- The browser scope of `spawn.ts`, which limits the CPU use of the browser a command starts

Provides:
- The output text of one browser command, or for a screenshot the path of the saved file
- A refusal before anything runs when `open` names another origin or a command or option is not allowed; a page that navigates away, as after a click, is held only by agent-browser's allowed domain

Invariants:
- Every run carries the review's session and the preview host as the only allowed domain
- Every run goes through the browser scope, because any command may be the one that starts the browser
- `open` accepts only the preview's origin or a path resolved against it
- Any argument starting with `-` that is not listed for the command is refused, because agent-browser reads global flags such as `--session` or `--cdp` anywhere on the line

Facts:
- The command handed to `exec` starts with `systemd-run` where a user manager is reachable: a fake that looks for agent-browser as the first word misses it
- `wait --fn` is left out on purpose: it runs JavaScript in the page
- A text value that starts with `-` is refused as well, for `fill` and `type` too
- The tool picks the screenshot path, so nothing is written to the worktree; the name counts the files already in the directory
- The reduced-motion flag goes on every call because any command may be the one that starts Chrome, and animated pages cost several CPU cores
- Closing the browser is not done here but by the code that manages app claims

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/agent-values.ts`](../actions/agent-values.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REVIEW_BROWSER_SESSION_VALUE`](#interface-REVIEW_BROWSER_SESSION_VALUE) | constant | ×3 | ×3 |  | `packages/agent-factory/src/task/review-browser.ts:25` |
| [`REVIEW_PREVIEW_URL_VALUE`](#interface-REVIEW_PREVIEW_URL_VALUE) | constant | ×3 | ×3 |  | `packages/agent-factory/src/task/review-browser.ts:24` |
| [`REVIEW_SCREENSHOTS_VALUE`](#interface-REVIEW_SCREENSHOTS_VALUE) | constant | ×3 | ×3 |  | `packages/agent-factory/src/task/review-browser.ts:26` |
| [`BROWSER_COMMANDS`](#interface-BROWSER_COMMANDS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/review-browser.ts:59` |
| [`runReviewBrowser`](#interface-runReviewBrowser) | function | ×1 | ×1 | Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it. | `packages/agent-factory/src/task/review-browser.ts:103-149` |
| [`BROWSER_COMMAND_OPTIONS`](#interface-BROWSER_COMMAND_OPTIONS) | constant | ×0 | ×0 | Every command the reviewer may run, with the options it may take. | `packages/agent-factory/src/task/review-browser.ts:34-57` |
| [`BrowserCall`](#interface-BrowserCall) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/review-browser.ts:61-64` |
| [`BrowserCommand`](#interface-BrowserCommand) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/review-browser.ts:58` |
| [`ReviewValue`](#interface-ReviewValue) | type | ×0 | ×0 | Reads one agent value of the current review. | `packages/agent-factory/src/task/review-browser.ts:67` |

<a id="interface-REVIEW_BROWSER_SESSION_VALUE"></a>

**`REVIEW_BROWSER_SESSION_VALUE`** · `packages/agent-factory/src/task/review-browser.ts:25` · constant · ×3 files · ×3 uses

```ts
export const REVIEW_BROWSER_SESSION_VALUE
```

<a id="interface-REVIEW_PREVIEW_URL_VALUE"></a>

**`REVIEW_PREVIEW_URL_VALUE`** · `packages/agent-factory/src/task/review-browser.ts:24` · constant · ×3 files · ×3 uses

```ts
export const REVIEW_PREVIEW_URL_VALUE
```

<a id="interface-REVIEW_SCREENSHOTS_VALUE"></a>

**`REVIEW_SCREENSHOTS_VALUE`** · `packages/agent-factory/src/task/review-browser.ts:26` · constant · ×3 files · ×3 uses

```ts
export const REVIEW_SCREENSHOTS_VALUE
```

<a id="interface-BROWSER_COMMANDS"></a>

**`BROWSER_COMMANDS`** · `packages/agent-factory/src/task/review-browser.ts:59` · constant · ×1 files · ×2 uses

```ts
export const BROWSER_COMMANDS
```

<a id="interface-runReviewBrowser"></a>

**`runReviewBrowser`** · `packages/agent-factory/src/task/review-browser.ts:103-149` · function · ×1 files · ×1 uses

```ts
export async function runReviewBrowser(call: BrowserCall, value: ReviewValue, exec: Exec, cwd: string): Promise<{ text: string; isError: boolean }>
```

Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it.

<a id="interface-BROWSER_COMMAND_OPTIONS"></a>

**`BROWSER_COMMAND_OPTIONS`** · `packages/agent-factory/src/task/review-browser.ts:34-57` · constant · ×0 files · ×0 uses

```ts
export const BROWSER_COMMAND_OPTIONS
```

Every command the reviewer may run, with the options it may take.

<a id="interface-BrowserCall"></a>

**`BrowserCall`** · `packages/agent-factory/src/task/review-browser.ts:61-64` · interface · ×0 files · ×0 uses

```ts
export interface BrowserCall
```

<a id="interface-BrowserCommand"></a>

**`BrowserCommand`** · `packages/agent-factory/src/task/review-browser.ts:58` · type · ×0 files · ×0 uses

```ts
export type BrowserCommand
```

<a id="interface-ReviewValue"></a>

**`ReviewValue`** · `packages/agent-factory/src/task/review-browser.ts:67` · type · ×0 files · ×0 uses

```ts
export type ReviewValue
```

Reads one agent value of the current review.
