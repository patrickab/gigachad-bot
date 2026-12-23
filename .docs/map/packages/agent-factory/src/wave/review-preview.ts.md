# `packages/agent-factory/src/wave/review-preview.ts`

The running preview around a wave's final review, its one UI check (contracts review-preview, review-ui-checks,…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewState`](#interface-PreviewState) | type | ×1 | ×4 | A user-visible review's preview: ready with its URL and the reviewer's browser values, or why not. | `packages/agent-factory/src/wave/review-preview.ts:46` |
| [`WavePreviewRequest`](#interface-WavePreviewRequest) | interface | ×1 | ×1 | The wave's final review a preview runs for. | `packages/agent-factory/src/wave/review-preview.ts:32-43` |
| [`isUiCheckDue`](#interface-isUiCheckDue) | function | ×1 | ×1 | Whether the wave's UI check is due: `review_preview` declared and the wave's `changed` paths user-visible. | `packages/agent-factory/src/wave/review-preview.ts:55-57` |
| [`previewInstruction`](#interface-previewInstruction) | function | ×1 | ×1 | The reviewer's instruction lines on the preview and the wave's UI checks (`uiChecks`); none when no preview applies. | `packages/agent-factory/src/wave/review-preview.ts:115-122` |
| [`recordedUiChecks`](#interface-recordedUiChecks) | function | ×1 | ×1 | The UI checks a final review records: the verdict's own without a preview; with one that did not come up, one… | `packages/agent-factory/src/wave/review-preview.ts:129-137` |
| [`withWavePreview`](#interface-withWavePreview) | function | ×1 | ×1 | Runs `review` with the wave's preview when its UI check is due (null: no preview applies), then closes the review's… | `packages/agent-factory/src/wave/review-preview.ts:99-112` |
| [`isUserVisibleChange`](#interface-isUserVisibleChange) | function | ×0 | ×0 | Whether a changed path matches one of the declared user-visible globs. | `packages/agent-factory/src/wave/review-preview.ts:49-52` |

<a id="interface-PreviewState"></a>

**`PreviewState`** · `packages/agent-factory/src/wave/review-preview.ts:46` · type · ×1 files · ×4 uses

```ts
export type PreviewState
```

A user-visible review's preview: ready with its URL and the reviewer's browser values, or why not.

<a id="interface-WavePreviewRequest"></a>

**`WavePreviewRequest`** · `packages/agent-factory/src/wave/review-preview.ts:32-43` · interface · ×1 files · ×1 uses

```ts
export interface WavePreviewRequest
```

The wave's final review a preview runs for.

<a id="interface-isUiCheckDue"></a>

**`isUiCheckDue`** · `packages/agent-factory/src/wave/review-preview.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function isUiCheckDue(declaration: ReviewPreview | undefined, changed: readonly string[]): declaration is ReviewPreview
```

Whether the wave's UI check is due: `review_preview` declared and the wave's `changed` paths user-visible.

<a id="interface-previewInstruction"></a>

**`previewInstruction`** · `packages/agent-factory/src/wave/review-preview.ts:115-122` · function · ×1 files · ×1 uses

```ts
export function previewInstruction(preview: PreviewState | null, uiChecks: readonly string[]): string[]
```

The reviewer's instruction lines on the preview and the wave's UI checks (`uiChecks`); none when no preview applies.

<a id="interface-recordedUiChecks"></a>

**`recordedUiChecks`** · `packages/agent-factory/src/wave/review-preview.ts:129-137` · function · ×1 files · ×1 uses

```ts
export function recordedUiChecks(preview: PreviewState | null, uiProves: readonly string[], verdictChecks: readonly UiCheck[]): UiCheck[] | undefined
```

The UI checks a final review records: the verdict's own without a preview; with one that did not come up, one
`not_checked` check per `ui` test (`uiProves`, else one on the change's user-visible behaviour) carrying the
reason; with a ready one whose verdict holds none, one `not_checked` check saying so. Absent: no UI review ran.

<a id="interface-withWavePreview"></a>

**`withWavePreview`** · `packages/agent-factory/src/wave/review-preview.ts:99-112` · function · ×1 files · ×1 uses

```ts
export async function withWavePreview<T>(request: WavePreviewRequest, deps: { exec: Exec; log: (text: string) => void }, review: (preview: PreviewState | null) => Promise<T>): Promise<T>
```

Runs `review` with the wave's preview when its UI check is due (null: no preview applies), then closes the review's
browser and stops the preview; a failing close or stop is logged, the verdict stays.

<a id="interface-isUserVisibleChange"></a>

**`isUserVisibleChange`** · `packages/agent-factory/src/wave/review-preview.ts:49-52` · function · ×0 files · ×0 uses

```ts
export function isUserVisibleChange(userVisible: readonly string[], changed: readonly string[]): boolean
```

Whether a changed path matches one of the declared user-visible globs.
