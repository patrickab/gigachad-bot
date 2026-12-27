# `src/frontend/lib/perf/view.ts`

What the user has in front: surface, size class, device and whether an answer streams (contract browser-records).

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)
- [`src/frontend/lib/perf/recording.ts`](recording.ts.md)
- [`src/frontend/lib/platform/index.ts`](../platform/index.ts.md)

## Imported by

- [`src/frontend/lib/perf/index.ts`](index.ts.md)
- [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md)
- [`src/frontend/lib/perf/records.ts`](records.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](requestHeaders.ts.md)
- [`src/frontend/lib/perf/smoothness.ts`](smoothness.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`showSurface`](#interface-showSurface) | function | ×7 | ×6 | Note `surface` as shown, with the `count` of what it lists; call from an effect of the view, returns the release. | `src/frontend/lib/perf/view.ts:21-29` |
| [`Surface`](#interface-Surface) | type | ×4 | ×3 |  | `src/frontend/lib/perf/view.ts:7-8` |
| [`viewDetail`](#interface-viewDetail) | function | ×4 | ×7 | The surface in front, its size class where it is known, and the device. | `src/frontend/lib/perf/view.ts:55-62` |
| [`isStreaming`](#interface-isStreaming) | function | ×1 | ×1 |  | `src/frontend/lib/perf/view.ts:36-38` |
| [`setStreaming`](#interface-setStreaming) | function | ×1 | ×1 | Note whether an answer streams in the view in front. | `src/frontend/lib/perf/view.ts:32-34` |
| [`sizeClassOf`](#interface-sizeClassOf) | function | ×1 | ×1 |  | `src/frontend/lib/perf/view.ts:40-45` |
| [`Device`](#interface-Device) | type | ×0 | ×0 |  | `src/frontend/lib/perf/view.ts:9` |
| [`SizeClass`](#interface-SizeClass) | type | ×0 | ×0 |  | `src/frontend/lib/perf/view.ts:10` |

<a id="interface-showSurface"></a>

**`showSurface`** · `src/frontend/lib/perf/view.ts:21-29` · function · ×7 files · ×6 uses

```ts
export function showSurface(surface: Surface, count?: number): () => void
```

Note `surface` as shown, with the `count` of what it lists; call from an effect of the view, returns the release.

<a id="interface-Surface"></a>

**`Surface`** · `src/frontend/lib/perf/view.ts:7-8` · type · ×4 files · ×3 uses

```ts
export type Surface
```

<a id="interface-viewDetail"></a>

**`viewDetail`** · `src/frontend/lib/perf/view.ts:55-62` · function · ×4 files · ×7 uses

```ts
export function viewDetail(): { surface: Surface; device: Device; size?: SizeClass }
```

The surface in front, its size class where it is known, and the device.

<a id="interface-isStreaming"></a>

**`isStreaming`** · `src/frontend/lib/perf/view.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function isStreaming(): boolean
```

<a id="interface-setStreaming"></a>

**`setStreaming`** · `src/frontend/lib/perf/view.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function setStreaming(isStreaming: boolean): void
```

Note whether an answer streams in the view in front.

<a id="interface-sizeClassOf"></a>

**`sizeClassOf`** · `src/frontend/lib/perf/view.ts:40-45` · function · ×1 files · ×1 uses

```ts
export function sizeClassOf(count: number): SizeClass
```

<a id="interface-Device"></a>

**`Device`** · `src/frontend/lib/perf/view.ts:9` · type · ×0 files · ×0 uses

```ts
export type Device
```

<a id="interface-SizeClass"></a>

**`SizeClass`** · `src/frontend/lib/perf/view.ts:10` · type · ×0 files · ×0 uses

```ts
export type SizeClass
```
