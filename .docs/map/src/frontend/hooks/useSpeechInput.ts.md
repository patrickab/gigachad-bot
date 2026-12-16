# `src/frontend/hooks/useSpeechInput.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](../lib/backend/api/index.ts.md)

## Imported by

- [`src/frontend/components/ui/Composer.tsx`](../components/ui/Composer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSpeechInput`](#interface-useSpeechInput) | function | ×1 | ×1 | Dictate into `text` through the backend's voxtype. | `src/frontend/hooks/useSpeechInput.ts:132-241` |
| [`DictationPreview`](#interface-DictationPreview) | interface | ×0 | ×0 | What the preview shows: `settled` stays as it is, `tentative` may still change. | `src/frontend/hooks/useSpeechInput.ts:94-97` |
| [`Segmenter`](#interface-Segmenter) | class | ×0 | ×0 | Cuts the microphone stream into segments at speech pauses, so each segment is transcribed once and its text stays.… | `src/frontend/hooks/useSpeechInput.ts:38-77` |
| [`agree`](#interface-agree) | function | ×0 | ×0 | Local agreement: the words two consecutive transcripts share from the start are settled and never change again. Answers… | `src/frontend/hooks/useSpeechInput.ts:85-91` |
| [`encodeWav`](#interface-encodeWav) | function | ×0 | ×0 | 16-bit PCM WAV of mono `chunks`. | `src/frontend/hooks/useSpeechInput.ts:17-32` |

<a id="interface-useSpeechInput"></a>

**`useSpeechInput`** · `src/frontend/hooks/useSpeechInput.ts:132-241` · function · ×1 files · ×1 uses

```ts
export function useSpeechInput(text: string, setText: (text: string) => void, onResult?: () => void)
```

Dictate into `text` through the backend's voxtype.

- Recording runs until toggled off, `preview` meanwhile streams the transcript
- Each pause closes a segment that is transcribed once; its text is final
- On stop the last segment is transcribed and all segments are appended to `text`, then `onResult` runs

<a id="interface-DictationPreview"></a>

**`DictationPreview`** · `src/frontend/hooks/useSpeechInput.ts:94-97` · interface · ×0 files · ×0 uses

```ts
export interface DictationPreview
```

What the preview shows: `settled` stays as it is, `tentative` may still change.

<a id="interface-Segmenter"></a>

**`Segmenter`** · `src/frontend/hooks/useSpeechInput.ts:38-77` · class · ×0 files · ×0 uses

```ts
export class Segmenter
```

Cuts the microphone stream into segments at speech pauses, so each segment is transcribed once and its text stays.
Speech is a block louder than four times the noise floor, which follows the quietest recent level.

<a id="interface-agree"></a>

**`agree`** · `src/frontend/hooks/useSpeechInput.ts:85-91` · function · ×0 files · ×0 uses

```ts
export function agree(settled: string[], previous: string[], next: string[]): { settled: string[]; tentative: string[] }
```

Local agreement: the words two consecutive transcripts share from the start are settled and never change again.
Answers the settled words (growing only) and the tentative rest of `next`.

<a id="interface-encodeWav"></a>

**`encodeWav`** · `src/frontend/hooks/useSpeechInput.ts:17-32` · function · ×0 files · ×0 uses

```ts
export function encodeWav(chunks: Float32Array[], sampleRate: number): Blob
```

16-bit PCM WAV of mono `chunks`.
