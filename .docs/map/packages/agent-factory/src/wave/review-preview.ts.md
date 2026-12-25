# `packages/agent-factory/src/wave/review-preview.ts`

Starts a running preview of the app around a wave's final review so the reviewer can check the UI in a browser.

A repository declares in its factory.yaml how to start and stop a preview and which paths users can see. When the wave's change touches such a path, the preview runs during the final review and the reviewer gets its address and a browser session. This is the only UI check of a wave, so when the preview does not come up its checks are recorded as not made instead of being dropped.

Consumes:
- The review_preview declaration: start and stop commands, a ready timeout and globs of user-visible paths
- The start command's contract: exit 0 and an http(s) URL as the last non-empty line of its stdout
- A prepared folder borrowed at the reviewed commit, where both commands run
- The caller's command executor, for start, browser close and stop alike

Provides:
- A wrapper that runs the review with the preview up and cleans up afterwards
- The rule whether a wave's UI check is due
- The reviewer's instructions on the preview, and the UI checks to record with the verdict

Invariants:
- Stop is asked for after every start, also a failed or timed-out one, and the review's browser is closed before it
- The borrowed folder is given back only after stop; a review without a due UI check borrows none
- The reviewer gets the browser values only when the preview is ready
- A preview that did not come up, or a verdict without any check, is recorded as not checked with the reason; a verdict that lists only some of the wave's checks is recorded as it is, without naming the missing ones

Facts:
- The wave runner passes its cancellable executor: once the review is cancelled, browser close and stop are not started and report as killed, so the preview is left running in a folder that is given back
- The commands get the wave's id as FACTORY_TASK_ID: a repository's script may rely only on it being unique to the reviewed checkout
- Ready also requires one request to the URL to answer below 500; redirects are not followed and count as an answer
- The folder's packages are refreshed before the start; a failing borrow or refresh fails the review instead of marking the preview not ready
- A failing browser close or a stop that exits non-zero is only logged, the verdict stays
- Start output beyond the kept limit counts as printing no URL

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewState`](#interface-PreviewState) | type | ×1 | ×4 | A user-visible review's preview: ready with its URL and the reviewer's browser values, or why not. | `packages/agent-factory/src/wave/review-preview.ts:58` |
| [`WavePreviewRequest`](#interface-WavePreviewRequest) | interface | ×1 | ×1 | The wave's final review a preview runs for. | `packages/agent-factory/src/wave/review-preview.ts:42-55` |
| [`isUiCheckDue`](#interface-isUiCheckDue) | function | ×1 | ×1 | Whether the wave's UI check is due: `review_preview` declared and the wave's `changed` paths user-visible. | `packages/agent-factory/src/wave/review-preview.ts:76-78` |
| [`previewInstruction`](#interface-previewInstruction) | function | ×1 | ×1 | The reviewer's instruction lines on the preview and the wave's UI checks (`uiChecks`); none when no preview applies. | `packages/agent-factory/src/wave/review-preview.ts:148-155` |
| [`recordedUiChecks`](#interface-recordedUiChecks) | function | ×1 | ×1 | The UI checks a final review records: the verdict's own without a preview; with one that did not come up, one… | `packages/agent-factory/src/wave/review-preview.ts:162-170` |
| [`withWavePreview`](#interface-withWavePreview) | function | ×1 | ×1 | Runs `review` with the wave's preview when its UI check is due (null: no preview applies), then closes the review's… | `packages/agent-factory/src/wave/review-preview.ts:126-145` |
| [`WavePreviewDeps`](#interface-WavePreviewDeps) | interface | ×0 | ×0 |  | `packages/agent-factory/src/wave/review-preview.ts:60-67` |
| [`isUserVisibleChange`](#interface-isUserVisibleChange) | function | ×0 | ×0 | Whether a changed path matches one of the declared user-visible globs. | `packages/agent-factory/src/wave/review-preview.ts:70-73` |

<a id="interface-PreviewState"></a>

**`PreviewState`** · `packages/agent-factory/src/wave/review-preview.ts:58` · type · ×1 files · ×4 uses

```ts
export type PreviewState
```

A user-visible review's preview: ready with its URL and the reviewer's browser values, or why not.

<a id="interface-WavePreviewRequest"></a>

**`WavePreviewRequest`** · `packages/agent-factory/src/wave/review-preview.ts:42-55` · interface · ×1 files · ×1 uses

```ts
export interface WavePreviewRequest
```

The wave's final review a preview runs for.

<a id="interface-isUiCheckDue"></a>

**`isUiCheckDue`** · `packages/agent-factory/src/wave/review-preview.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function isUiCheckDue(declaration: ReviewPreview | undefined, changed: readonly string[]): declaration is ReviewPreview
```

Whether the wave's UI check is due: `review_preview` declared and the wave's `changed` paths user-visible.

<a id="interface-previewInstruction"></a>

**`previewInstruction`** · `packages/agent-factory/src/wave/review-preview.ts:148-155` · function · ×1 files · ×1 uses

```ts
export function previewInstruction(preview: PreviewState | null, uiChecks: readonly string[]): string[]
```

The reviewer's instruction lines on the preview and the wave's UI checks (`uiChecks`); none when no preview applies.

<a id="interface-recordedUiChecks"></a>

**`recordedUiChecks`** · `packages/agent-factory/src/wave/review-preview.ts:162-170` · function · ×1 files · ×1 uses

```ts
export function recordedUiChecks(preview: PreviewState | null, uiProves: readonly string[], verdictChecks: readonly UiCheck[]): UiCheck[] | undefined
```

The UI checks a final review records: the verdict's own without a preview; with one that did not come up, one
`not_checked` check per `ui` test (`uiProves`, else one on the change's user-visible behaviour) carrying the
reason; with a ready one whose verdict holds none, one `not_checked` check saying so. Absent: no UI review ran.

<a id="interface-withWavePreview"></a>

**`withWavePreview`** · `packages/agent-factory/src/wave/review-preview.ts:126-145` · function · ×1 files · ×1 uses

```ts
export async function withWavePreview<T>(request: WavePreviewRequest, deps: WavePreviewDeps, review: (preview: PreviewState | null) => Promise<T>): Promise<T | null>
```

Runs `review` with the wave's preview when its UI check is due (null: no preview applies), then closes the review's
browser and stops the preview; a failing close or stop is logged, the verdict stays. Null when cancelled before the
review began.

<a id="interface-WavePreviewDeps"></a>

**`WavePreviewDeps`** · `packages/agent-factory/src/wave/review-preview.ts:60-67` · interface · ×0 files · ×0 uses

```ts
export interface WavePreviewDeps
```

<a id="interface-isUserVisibleChange"></a>

**`isUserVisibleChange`** · `packages/agent-factory/src/wave/review-preview.ts:70-73` · function · ×0 files · ×0 uses

```ts
export function isUserVisibleChange(userVisible: readonly string[], changed: readonly string[]): boolean
```

Whether a changed path matches one of the declared user-visible globs.
