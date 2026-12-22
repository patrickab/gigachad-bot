# `packages/agent-factory/src/wave/review-preview.ts`

The running preview around one task review (contracts review-preview, review-ui-checks): when the task's change touches…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewState`](#interface-PreviewState) | type | ×1 | ×4 | A user-visible review's preview: ready with its URL and the reviewer's browser values, or why not. | `packages/agent-factory/src/wave/review-preview.ts:41` |
| [`TaskPreviewRequest`](#interface-TaskPreviewRequest) | interface | ×1 | ×1 | The task review a preview runs for. | `packages/agent-factory/src/wave/review-preview.ts:27-38` |
| [`previewInstruction`](#interface-previewInstruction) | function | ×1 | ×1 | The reviewer's instruction line on the preview; none when no preview applies. | `packages/agent-factory/src/wave/review-preview.ts:106-112` |
| [`recordedUiChecks`](#interface-recordedUiChecks) | function | ×1 | ×1 | The UI checks a task review records: the verdict's own without a preview; with one that did not come up, one… | `packages/agent-factory/src/wave/review-preview.ts:119-127` |
| [`withTaskPreview`](#interface-withTaskPreview) | function | ×1 | ×1 | Runs `review` with the task's preview when its change is user-visible (null: no preview applies, today's review), then… | `packages/agent-factory/src/wave/review-preview.ts:89-103` |
| [`isUserVisibleChange`](#interface-isUserVisibleChange) | function | ×0 | ×0 | Whether a changed path matches one of the declared user-visible globs. | `packages/agent-factory/src/wave/review-preview.ts:44-47` |

<a id="interface-PreviewState"></a>

**`PreviewState`** · `packages/agent-factory/src/wave/review-preview.ts:41` · type · ×1 files · ×4 uses

```ts
export type PreviewState
```

A user-visible review's preview: ready with its URL and the reviewer's browser values, or why not.

<a id="interface-TaskPreviewRequest"></a>

**`TaskPreviewRequest`** · `packages/agent-factory/src/wave/review-preview.ts:27-38` · interface · ×1 files · ×1 uses

```ts
export interface TaskPreviewRequest
```

The task review a preview runs for.

<a id="interface-previewInstruction"></a>

**`previewInstruction`** · `packages/agent-factory/src/wave/review-preview.ts:106-112` · function · ×1 files · ×1 uses

```ts
export function previewInstruction(preview: PreviewState | null): string[]
```

The reviewer's instruction line on the preview; none when no preview applies.

<a id="interface-recordedUiChecks"></a>

**`recordedUiChecks`** · `packages/agent-factory/src/wave/review-preview.ts:119-127` · function · ×1 files · ×1 uses

```ts
export function recordedUiChecks(preview: PreviewState | null, uiProves: readonly string[], verdictChecks: readonly UiCheck[]): UiCheck[] | undefined
```

The UI checks a task review records: the verdict's own without a preview; with one that did not come up, one
`not_checked` check per `ui` test (`uiProves`, else one on the change's user-visible behaviour) carrying the
reason; with a ready one whose verdict holds none, one `not_checked` check saying so. Absent: no UI review ran.

<a id="interface-withTaskPreview"></a>

**`withTaskPreview`** · `packages/agent-factory/src/wave/review-preview.ts:89-103` · function · ×1 files · ×1 uses

```ts
export async function withTaskPreview<T>(request: TaskPreviewRequest, deps: { exec: Exec; log: (text: string) => void }, review: (preview: PreviewState | null) => Promise<T>): Promise<T>
```

Runs `review` with the task's preview when its change is user-visible (null: no preview applies, today's review),
then closes the review's browser and stops the preview; a failing close or stop is logged, the verdict stays.

<a id="interface-isUserVisibleChange"></a>

**`isUserVisibleChange`** · `packages/agent-factory/src/wave/review-preview.ts:44-47` · function · ×0 files · ×0 uses

```ts
export function isUserVisibleChange(userVisible: readonly string[], changed: readonly string[]): boolean
```

Whether a changed path matches one of the declared user-visible globs.
