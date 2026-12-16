# `src/frontend/features/editor/architecture/architectureSketch.ts`

?

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`roughSeed`](#interface-roughSeed) | function | ×2 | ×2 | A stable non-zero seed for an id, so its sketch never changes between renders. | `src/frontend/features/editor/architecture/architectureSketch.ts:8-12` |
| [`edgeSketchPaths`](#interface-edgeSketchPaths) | function | ×1 | ×1 | Curved connections draw as a single wobbly line: rough.js's doubled stroke reads as jitter at edge scale rather than… | `src/frontend/features/editor/architecture/architectureSketch.ts:16-20` |
| [`nodeSketchPaths`](#interface-nodeSketchPaths) | function | ×1 | ×1 | A rounded rectangle, sketched by rough.js like Excalidraw's boxes. The fill is sketched too, so it follows the… | `src/frontend/features/editor/architecture/architectureSketch.ts:26-31` |

<a id="interface-roughSeed"></a>

**`roughSeed`** · `src/frontend/features/editor/architecture/architectureSketch.ts:8-12` · function · ×2 files · ×2 uses

```ts
export function roughSeed(id: string): number
```

A stable non-zero seed for an id, so its sketch never changes between renders.

<a id="interface-edgeSketchPaths"></a>

**`edgeSketchPaths`** · `src/frontend/features/editor/architecture/architectureSketch.ts:16-20` · function · ×1 files · ×1 uses

```ts
export function edgeSketchPaths(d: string, seed: number, strokeWidth: number)
```

Curved connections draw as a single wobbly line: rough.js's doubled stroke
reads as jitter at edge scale rather than pencil. Elbow connections stay crisp.

<a id="interface-nodeSketchPaths"></a>

**`nodeSketchPaths`** · `src/frontend/features/editor/architecture/architectureSketch.ts:26-31` · function · ×1 files · ×1 uses

```ts
export function nodeSketchPaths(width: number, height: number, seed: number, strokeWidth: number)
```

A rounded rectangle, sketched by rough.js like Excalidraw's boxes. The fill
is sketched too, so it follows the outline's wobble instead of sitting under
it as a perfect CSS shape. rough.js only echoes `fill` back on the fill path;
the actual colour comes from CSS so it tracks the theme.
