# `packages/agent-factory/src/task/review-browser.ts`

Runs the reviewer's browser commands, confined to the preview of the change under review.

A reviewer can look at the running preview of a change through a `browser` tool. Each tool call becomes one agent-browser command here, after checks that keep it on the preview's address and away from flags that would escape it. Agents that claimed an app use the same path for their browser calls.

Consumes:
- Per-review values set by the factory: preview URL, browser session name, screenshot directory
- The agent-browser command line program, and Chrome's proxy, WebRTC and WebGL2 switches
- The browser scope of `spawn.ts`, which limits the CPU use of the browser a command starts
- harness-bridge's handling of a failed browser command, which decides whether the page is added to the answer and caps it

Provides:
- The output text of one browser command, or for a screenshot the path of the saved file
- A failed command is answered with its error and, where harness-bridge's rule asks for it, the page as it is now
- Pointer drags, a chosen viewport size and typing into the focused element, besides navigation, element actions and page reads
- A refusal before anything runs when no preview URL is set, when `open` names another origin, when a command or option is not allowed, or when `drag`, `viewport` or `keyboard` get arguments of the wrong number or form
- Whatever a page does by itself (navigation, redirect, frame, fetch, WebSocket, any worker, WebRTC) reaches only the preview's host, on any port of it

Invariants:
- Every run carries the review's session and sends all of Chrome's traffic except that to the preview host to a dead proxy
- The proxy bypass list starts with `<-loopback>`: without it Chrome reaches every loopback address past the proxy
- WebRTC UDP does not follow the proxy and needs its own switch
- Chrome is always started locally: an attached browser (`cdp`, provider or auto-connect in the user's agent-browser config or environment) would have no restriction, so each run overrides these
- Every run goes through the browser scope, because any command may be the one that starts the browser
- `open` accepts only the preview's origin or a path resolved against it
- Any argument starting with `-` that is not listed for the command is refused, because agent-browser reads global flags such as `--session` or `--cdp` anywhere on the line

Facts:
- agent-browser's `--allowed-domains` is not used: its page JavaScript drops the fragment of a worker's URL and the `WebSocket.OPEN` constant, so Turbopack workers fail and the Neovim editor never starts
- WebGL2 is off because headless Chrome draws xterm's WebGL2 canvas black; WebGL 1 stays on for 3D plots
- The launch flags go on every call: agent-browser relaunches the browser when a call's flags differ from those it was started with, which would lose the page and the viewport size
- `viewport` and `keyboard` are this tool's names for agent-browser's `set viewport` and `keyboard type`
- The command handed to `exec` starts with `systemd-run` where a user manager is reachable: a fake that looks for agent-browser as the first word misses it
- `wait --fn` is left out on purpose: it runs JavaScript in the page
- A text value that starts with `-` is refused as well, for `fill`, `type` and `keyboard` too
- The tool picks the screenshot path, so nothing is written to the worktree; the name counts the files already in the directory
- Animated pages cost several CPU cores, so pages are asked for reduced motion
- The page read after a failure runs without `--max-output`, which would cut off the page's end
- Closing the browser is not done here but by the code that manages app claims

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROWSER_COMMANDS`](#interface-BROWSER_COMMANDS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/review-browser.ts:74` |
| [`runReviewBrowser`](#interface-runReviewBrowser) | function | ×1 | ×1 | Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it. | `packages/agent-factory/src/task/review-browser.ts:127-181` |
| [`BROWSER_COMMAND_OPTIONS`](#interface-BROWSER_COMMAND_OPTIONS) | constant | ×0 | ×0 | Every command the reviewer may run, with the options it may take. | `packages/agent-factory/src/task/review-browser.ts:46-72` |
| [`BrowserCall`](#interface-BrowserCall) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/review-browser.ts:76-79` |
| [`BrowserCommand`](#interface-BrowserCommand) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/review-browser.ts:73` |
| [`ReviewValue`](#interface-ReviewValue) | type | ×0 | ×0 | Reads one agent value of the current review. | `packages/agent-factory/src/task/review-browser.ts:82` |

<a id="interface-BROWSER_COMMANDS"></a>

**`BROWSER_COMMANDS`** · `packages/agent-factory/src/task/review-browser.ts:74` · constant · ×1 files · ×2 uses

```ts
export const BROWSER_COMMANDS
```

<a id="interface-runReviewBrowser"></a>

**`runReviewBrowser`** · `packages/agent-factory/src/task/review-browser.ts:127-181` · function · ×1 files · ×1 uses

```ts
export async function runReviewBrowser(call: BrowserCall, value: ReviewValue, exec: Exec, cwd: string): Promise<{ text: string; isError: boolean }>
```

Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it.

<a id="interface-BROWSER_COMMAND_OPTIONS"></a>

**`BROWSER_COMMAND_OPTIONS`** · `packages/agent-factory/src/task/review-browser.ts:46-72` · constant · ×0 files · ×0 uses

```ts
export const BROWSER_COMMAND_OPTIONS
```

Every command the reviewer may run, with the options it may take.

<a id="interface-BrowserCall"></a>

**`BrowserCall`** · `packages/agent-factory/src/task/review-browser.ts:76-79` · interface · ×0 files · ×0 uses

```ts
export interface BrowserCall
```

<a id="interface-BrowserCommand"></a>

**`BrowserCommand`** · `packages/agent-factory/src/task/review-browser.ts:73` · type · ×0 files · ×0 uses

```ts
export type BrowserCommand
```

<a id="interface-ReviewValue"></a>

**`ReviewValue`** · `packages/agent-factory/src/task/review-browser.ts:82` · type · ×0 files · ×0 uses

```ts
export type ReviewValue
```

Reads one agent value of the current review.
