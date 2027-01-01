# `src/frontend/hooks/useSpeechInput.ts`

React hook for dictation: records the microphone and turns speech into text in an input field

The backend's speech recogniser (voxtype) cannot stream, so the recording is cut into segments at speech pauses and each is transcribed once. Meanwhile the open segment is transcribed again about every second for a live preview. On stop all segments are appended to the field's text.

Consumes:
- The backend's dictation request, which takes a 16 kHz mono WAV
- Microphone access and an AudioWorklet, loaded from a blob URL

Provides:
- Toggling dictation, a preview split into settled and still changing words, and a flag while the last segments are transcribed
- The transcript lands on the latest text, including edits typed during dictation; a caller whose displayed text lags passes a function that answers it at that moment

Invariants:
- Audio must be recorded at 16 kHz mono, because the backend does no conversion
- A preview answer for a segment that has closed since is dropped
- Only one preview request runs at a time

State:
- The running recording, its segments and pending requests live in a ref; unmounting stops its microphone

Facts:
- Speech is a block louder than four times a noise floor that follows the quietest recent level
- Noise bursts shorter than three blocks are dropped, and speech without a pause is cut every 25 seconds
- A failed preview request is ignored; the next one replaces it

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)

## Imported by

- [`src/frontend/components/ui/ComposerMicButton.tsx`](../components/ui/ComposerMicButton.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSpeechInput`](#interface-useSpeechInput) | function | ×1 | ×1 | Dictates until toggled off, then appends the transcript to `text`, or to what it answers then. Meanwhile `preview`… | `src/frontend/hooks/useSpeechInput.ts:158-281` |
| [`DictationPreview`](#interface-DictationPreview) | interface | ×0 | ×0 |  | `src/frontend/hooks/useSpeechInput.ts:126-129` |
| [`Segmenter`](#interface-Segmenter) | class | ×0 | ×0 | Cuts a microphone stream into segments of speech, at pauses or after `MAX_SEGMENT_SECONDS`. | `src/frontend/hooks/useSpeechInput.ts:71-110` |
| [`agree`](#interface-agree) | function | ×0 | ×0 | Settles the words that the transcripts `previous` and `next` of a growing recording share from the start. Settled words… | `src/frontend/hooks/useSpeechInput.ts:118-124` |
| [`encodeWav`](#interface-encodeWav) | function | ×0 | ×0 | 16-bit PCM WAV of mono `chunks`. | `src/frontend/hooks/useSpeechInput.ts:53-68` |

<a id="interface-useSpeechInput"></a>

**`useSpeechInput`** · `src/frontend/hooks/useSpeechInput.ts:158-281` · function · ×1 files · ×1 uses

```ts
export function useSpeechInput(text: string | (() => string), setText: (text: string) => void)
```

Dictates until toggled off, then appends the transcript to `text`, or to what it answers then. Meanwhile `preview` streams it and `text` stays editable.

<a id="interface-DictationPreview"></a>

**`DictationPreview`** · `src/frontend/hooks/useSpeechInput.ts:126-129` · interface · ×0 files · ×0 uses

```ts
export interface DictationPreview
```

<a id="interface-Segmenter"></a>

**`Segmenter`** · `src/frontend/hooks/useSpeechInput.ts:71-110` · class · ×0 files · ×0 uses

```ts
export class Segmenter
```

Cuts a microphone stream into segments of speech, at pauses or after `MAX_SEGMENT_SECONDS`.

<a id="interface-agree"></a>

**`agree`** · `src/frontend/hooks/useSpeechInput.ts:118-124` · function · ×0 files · ×0 uses

```ts
export function agree(settled: string[], previous: string[], next: string[]): { settled: string[]; tentative: string[] }
```

Settles the words that the transcripts `previous` and `next` of a growing recording share from the start.
Settled words never change again; the rest of `next` is tentative.

<a id="interface-encodeWav"></a>

**`encodeWav`** · `src/frontend/hooks/useSpeechInput.ts:53-68` · function · ×0 files · ×0 uses

```ts
export function encodeWav(chunks: Float32Array[], sampleRate: number): Blob
```

16-bit PCM WAV of mono `chunks`.
