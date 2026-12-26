# `src/frontend/hooks/useSpeechInput.ts`

React hook for dictation: records the microphone and turns speech into text in an input field

The backend's speech recogniser (voxtype) cannot stream, so the recording is cut into segments at speech pauses and each is transcribed once. Meanwhile the open segment is transcribed again about every second for a live preview, in which words two passes agree on stay fixed until the closed segment's own transcription replaces them. On stop all segments are appended to the field's text.

Consumes:
- The backend's dictation request, which takes a 16 kHz mono WAV
- Microphone access in a secure browser context

Provides:
- Toggling dictation, a preview split into settled and still changing words, and a flag while the last segments are transcribed
- The transcript lands on the latest text, including edits typed during dictation

Invariants:
- Audio must be recorded at 16 kHz mono, because the backend does no conversion
- A preview answer for a segment that has closed since is dropped
- Only one preview request runs at a time; slow answers skip ticks
- A toggle while microphone access is still being asked for is ignored: it neither asks again nor cancels the start

State:
- The running recording, its segments and pending requests live in a ref; unmounting stops its microphone
- Refs hold whether a start is waiting for the microphone and whether the hook is mounted; a microphone granted after the unmount is stopped at once and nothing is recorded

Facts:
- Speech is a block louder than four times a noise floor that follows the quietest recent level
- Noise bursts shorter than three blocks are dropped, and speech without a pause is cut every 25 seconds
- When a segment's transcription fails its preview text is kept and the user is alerted
- It uses the deprecated script processor audio node on purpose: it is widely supported and needs no separate worklet file

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)

## Imported by

- [`src/frontend/components/ui/ComposerMicButton.tsx`](../components/ui/ComposerMicButton.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSpeechInput`](#interface-useSpeechInput) | function | ×1 | ×1 | Dictate into `text` through the backend's voxtype. | `src/frontend/hooks/useSpeechInput.ts:133-257` |
| [`DictationPreview`](#interface-DictationPreview) | interface | ×0 | ×0 | What the preview shows: `settled` stays as it is, `tentative` may still change. | `src/frontend/hooks/useSpeechInput.ts:95-98` |
| [`Segmenter`](#interface-Segmenter) | class | ×0 | ×0 | Cuts the microphone stream into segments at speech pauses, so each segment is transcribed once and its text stays.… | `src/frontend/hooks/useSpeechInput.ts:39-78` |
| [`agree`](#interface-agree) | function | ×0 | ×0 | Local agreement: the words two consecutive transcripts share from the start are settled and never change again. Answers… | `src/frontend/hooks/useSpeechInput.ts:86-92` |
| [`encodeWav`](#interface-encodeWav) | function | ×0 | ×0 | 16-bit PCM WAV of mono `chunks`. | `src/frontend/hooks/useSpeechInput.ts:18-33` |

<a id="interface-useSpeechInput"></a>

**`useSpeechInput`** · `src/frontend/hooks/useSpeechInput.ts:133-257` · function · ×1 files · ×1 uses

```ts
export function useSpeechInput(text: string, setText: (text: string) => void, onResult?: () => void)
```

Dictate into `text` through the backend's voxtype.

- Recording runs until toggled off, `preview` meanwhile streams the transcript
- Each pause closes a segment that is transcribed once; its text is final
- On stop the last segment is transcribed and all segments are appended to `text`, then `onResult` runs

<a id="interface-DictationPreview"></a>

**`DictationPreview`** · `src/frontend/hooks/useSpeechInput.ts:95-98` · interface · ×0 files · ×0 uses

```ts
export interface DictationPreview
```

What the preview shows: `settled` stays as it is, `tentative` may still change.

<a id="interface-Segmenter"></a>

**`Segmenter`** · `src/frontend/hooks/useSpeechInput.ts:39-78` · class · ×0 files · ×0 uses

```ts
export class Segmenter
```

Cuts the microphone stream into segments at speech pauses, so each segment is transcribed once and its text stays.
Speech is a block louder than four times the noise floor, which follows the quietest recent level.

<a id="interface-agree"></a>

**`agree`** · `src/frontend/hooks/useSpeechInput.ts:86-92` · function · ×0 files · ×0 uses

```ts
export function agree(settled: string[], previous: string[], next: string[]): { settled: string[]; tentative: string[] }
```

Local agreement: the words two consecutive transcripts share from the start are settled and never change again.
Answers the settled words (growing only) and the tentative rest of `next`.

<a id="interface-encodeWav"></a>

**`encodeWav`** · `src/frontend/hooks/useSpeechInput.ts:18-33` · function · ×0 files · ×0 uses

```ts
export function encodeWav(chunks: Float32Array[], sampleRate: number): Blob
```

16-bit PCM WAV of mono `chunks`.
