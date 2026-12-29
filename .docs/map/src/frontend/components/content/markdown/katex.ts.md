# `src/frontend/components/content/markdown/katex.ts`

Loads the KaTeX formula renderer only when the first formula appears.

Consumes:
- The KaTeX library, imported on demand

Provides:
- KaTeX once loaded, and the formula's markdown source to show until then

State:
- The loaded library, the running load and the waiting listeners, in module variables

Facts:
- A failed load is forgotten, so the next formula tries again

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/markdown/formulas.tsx`](formulas.tsx.md)
- [`src/frontend/components/ui/composerEditor/liveMath.ts`](../../ui/composerEditor/liveMath.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formulaSource`](#interface-formulaSource) | function | ×2 | ×2 | The formula as it is written in markdown, shown until KaTeX is loaded. | `src/frontend/components/content/markdown/katex.ts:37-40` |
| [`katexIfLoaded`](#interface-katexIfLoaded) | constant | ×1 | ×1 |  | `src/frontend/components/content/markdown/katex.ts:10` |
| [`loadKatex`](#interface-loadKatex) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/katex.ts:12-22` |
| [`useKatex`](#interface-useKatex) | function | ×1 | ×2 | KaTeX, null until it is loaded. | `src/frontend/components/content/markdown/katex.ts:32-34` |

<a id="interface-formulaSource"></a>

**`formulaSource`** · `src/frontend/components/content/markdown/katex.ts:37-40` · function · ×2 files · ×2 uses

```ts
export function formulaSource(tex: string, isDisplay: boolean): string
```

The formula as it is written in markdown, shown until KaTeX is loaded.

<a id="interface-katexIfLoaded"></a>

**`katexIfLoaded`** · `src/frontend/components/content/markdown/katex.ts:10` · constant · ×1 files · ×1 uses

```ts
export const katexIfLoaded
```

<a id="interface-loadKatex"></a>

**`loadKatex`** · `src/frontend/components/content/markdown/katex.ts:12-22` · function · ×1 files · ×1 uses

```ts
export function loadKatex(): Promise<Katex>
```

<a id="interface-useKatex"></a>

**`useKatex`** · `src/frontend/components/content/markdown/katex.ts:32-34` · function · ×1 files · ×2 uses

```ts
export function useKatex(): Katex | null
```

KaTeX, null until it is loaded.
