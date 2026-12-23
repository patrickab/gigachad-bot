# `packages/agent-factory/src/task/review-browser.ts`

The reviewer's browser on the running preview: the values a review with a ready preview gets, the one agent-browser…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](../pi/agent-values.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REVIEW_BROWSER_SESSION_VALUE`](#interface-REVIEW_BROWSER_SESSION_VALUE) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/review-browser.ts:20` |
| [`REVIEW_PREVIEW_URL_VALUE`](#interface-REVIEW_PREVIEW_URL_VALUE) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/review-browser.ts:19` |
| [`REVIEW_SCREENSHOTS_VALUE`](#interface-REVIEW_SCREENSHOTS_VALUE) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/review-browser.ts:21` |
| [`BROWSER_COMMANDS`](#interface-BROWSER_COMMANDS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/review-browser.ts:55` |
| [`closeReviewBrowser`](#interface-closeReviewBrowser) | function | ×1 | ×1 | Closes the browser of `session`; agent-browser exits 0 also when none runs. | `packages/agent-factory/src/task/review-browser.ts:144-147` |
| [`runReviewBrowser`](#interface-runReviewBrowser) | function | ×1 | ×1 | Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it. | `packages/agent-factory/src/task/review-browser.ts:99-141` |
| [`BROWSER_COMMAND_OPTIONS`](#interface-BROWSER_COMMAND_OPTIONS) | constant | ×0 | ×0 | Every command the reviewer may run, with the options it may take. | `packages/agent-factory/src/task/review-browser.ts:30-53` |
| [`BrowserCall`](#interface-BrowserCall) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/review-browser.ts:57-60` |
| [`BrowserCommand`](#interface-BrowserCommand) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/review-browser.ts:54` |
| [`ReviewValue`](#interface-ReviewValue) | type | ×0 | ×0 | Reads one agent value of the current review. | `packages/agent-factory/src/task/review-browser.ts:63` |

<a id="interface-REVIEW_BROWSER_SESSION_VALUE"></a>

**`REVIEW_BROWSER_SESSION_VALUE`** · `packages/agent-factory/src/task/review-browser.ts:20` · constant · ×2 files · ×2 uses

```ts
export const REVIEW_BROWSER_SESSION_VALUE
```

<a id="interface-REVIEW_PREVIEW_URL_VALUE"></a>

**`REVIEW_PREVIEW_URL_VALUE`** · `packages/agent-factory/src/task/review-browser.ts:19` · constant · ×2 files · ×2 uses

```ts
export const REVIEW_PREVIEW_URL_VALUE
```

<a id="interface-REVIEW_SCREENSHOTS_VALUE"></a>

**`REVIEW_SCREENSHOTS_VALUE`** · `packages/agent-factory/src/task/review-browser.ts:21` · constant · ×2 files · ×2 uses

```ts
export const REVIEW_SCREENSHOTS_VALUE
```

<a id="interface-BROWSER_COMMANDS"></a>

**`BROWSER_COMMANDS`** · `packages/agent-factory/src/task/review-browser.ts:55` · constant · ×1 files · ×2 uses

```ts
export const BROWSER_COMMANDS
```

<a id="interface-closeReviewBrowser"></a>

**`closeReviewBrowser`** · `packages/agent-factory/src/task/review-browser.ts:144-147` · function · ×1 files · ×1 uses

```ts
export async function closeReviewBrowser(exec: Exec, session: string): Promise<void>
```

Closes the browser of `session`; agent-browser exits 0 also when none runs.

<a id="interface-runReviewBrowser"></a>

**`runReviewBrowser`** · `packages/agent-factory/src/task/review-browser.ts:99-141` · function · ×1 files · ×1 uses

```ts
export async function runReviewBrowser(call: BrowserCall, value: ReviewValue, exec: Exec, cwd: string): Promise<{ text: string; isError: boolean }>
```

Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it.

<a id="interface-BROWSER_COMMAND_OPTIONS"></a>

**`BROWSER_COMMAND_OPTIONS`** · `packages/agent-factory/src/task/review-browser.ts:30-53` · constant · ×0 files · ×0 uses

```ts
export const BROWSER_COMMAND_OPTIONS
```

Every command the reviewer may run, with the options it may take.

<a id="interface-BrowserCall"></a>

**`BrowserCall`** · `packages/agent-factory/src/task/review-browser.ts:57-60` · interface · ×0 files · ×0 uses

```ts
export interface BrowserCall
```

<a id="interface-BrowserCommand"></a>

**`BrowserCommand`** · `packages/agent-factory/src/task/review-browser.ts:54` · type · ×0 files · ×0 uses

```ts
export type BrowserCommand
```

<a id="interface-ReviewValue"></a>

**`ReviewValue`** · `packages/agent-factory/src/task/review-browser.ts:63` · type · ×0 files · ×0 uses

```ts
export type ReviewValue
```

Reads one agent value of the current review.
