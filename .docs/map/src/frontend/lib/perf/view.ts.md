# `src/frontend/lib/perf/view.ts`

Keeps what the user has in front for performance records: surface, list size, device and whether an answer streams.

A surface is a kind of screen, such as a chat, a canvas or a diff, which views report while they show it. Records and request headers take their description of the page from here.

Consumes:
- The page's path and the platform, to tell phone, desktop app and browser apart

Provides:
- Noting a surface as shown, with a release for when it goes
- The surface, device and size class in front now

State:
- The stack of shown surfaces and the streaming flag, in module variables

Facts:
- The panels beside a session (plans, diff) count as in front even when the session was shown later; otherwise the latest shown surface does
- While recording is off nothing is noted
- List sizes enter records only as classes such as `10-99`, not as counts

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
| [`showSurface`](#interface-showSurface) | function | ×7 | ×6 | Note `surface` as shown, with the `count` of what it lists. Returns the release. | `src/frontend/lib/perf/view.ts:20-28` |
| [`Surface`](#interface-Surface) | type | ×4 | ×3 |  | `src/frontend/lib/perf/view.ts:6-7` |
| [`viewDetail`](#interface-viewDetail) | function | ×4 | ×7 |  | `src/frontend/lib/perf/view.ts:52-59` |
| [`isStreaming`](#interface-isStreaming) | function | ×1 | ×1 |  | `src/frontend/lib/perf/view.ts:34-36` |
| [`setStreaming`](#interface-setStreaming) | function | ×1 | ×1 |  | `src/frontend/lib/perf/view.ts:30-32` |
| [`sizeClassOf`](#interface-sizeClassOf) | function | ×1 | ×1 |  | `src/frontend/lib/perf/view.ts:38-43` |
| [`Device`](#interface-Device) | type | ×0 | ×0 |  | `src/frontend/lib/perf/view.ts:8` |
| [`SizeClass`](#interface-SizeClass) | type | ×0 | ×0 |  | `src/frontend/lib/perf/view.ts:9` |

<a id="interface-showSurface"></a>

**`showSurface`** · `src/frontend/lib/perf/view.ts:20-28` · function · ×7 files · ×6 uses

```ts
export function showSurface(surface: Surface, count?: number): () => void
```

Note `surface` as shown, with the `count` of what it lists. Returns the release.

<a id="interface-Surface"></a>

**`Surface`** · `src/frontend/lib/perf/view.ts:6-7` · type · ×4 files · ×3 uses

```ts
export type Surface
```

<a id="interface-viewDetail"></a>

**`viewDetail`** · `src/frontend/lib/perf/view.ts:52-59` · function · ×4 files · ×7 uses

```ts
export function viewDetail(): { surface: Surface; device: Device; size?: SizeClass }
```

<a id="interface-isStreaming"></a>

**`isStreaming`** · `src/frontend/lib/perf/view.ts:34-36` · function · ×1 files · ×1 uses

```ts
export function isStreaming(): boolean
```

<a id="interface-setStreaming"></a>

**`setStreaming`** · `src/frontend/lib/perf/view.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function setStreaming(isStreaming: boolean): void
```

<a id="interface-sizeClassOf"></a>

**`sizeClassOf`** · `src/frontend/lib/perf/view.ts:38-43` · function · ×1 files · ×1 uses

```ts
export function sizeClassOf(count: number): SizeClass
```

<a id="interface-Device"></a>

**`Device`** · `src/frontend/lib/perf/view.ts:8` · type · ×0 files · ×0 uses

```ts
export type Device
```

<a id="interface-SizeClass"></a>

**`SizeClass`** · `src/frontend/lib/perf/view.ts:9` · type · ×0 files · ×0 uses

```ts
export type SizeClass
```
