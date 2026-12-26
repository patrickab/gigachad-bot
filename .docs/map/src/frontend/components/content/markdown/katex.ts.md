# `src/frontend/components/content/markdown/katex.ts`

KaTeX, loaded with the first formula: most texts and drafts have none, and it weighs more than the app's own start code.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/markdown/formulas.tsx`](formulas.tsx.md)
- [`src/frontend/components/ui/composerEditor/liveMath.ts`](../../ui/composerEditor/liveMath.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formulaSource`](#interface-formulaSource) | function | ×2 | ×2 | The formula as it is written, so what is copied before KaTeX is there is right too. | `src/frontend/components/content/markdown/katex.ts:40-43` |
| [`katexIfLoaded`](#interface-katexIfLoaded) | constant | ×1 | ×1 | KaTeX if it is loaded already. | `src/frontend/components/content/markdown/katex.ts:13` |
| [`loadKatex`](#interface-loadKatex) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/katex.ts:15-25` |
| [`useKatex`](#interface-useKatex) | function | ×1 | ×2 | KaTeX once it is loaded, which the first caller starts. | `src/frontend/components/content/markdown/katex.ts:35-37` |

<a id="interface-formulaSource"></a>

**`formulaSource`** · `src/frontend/components/content/markdown/katex.ts:40-43` · function · ×2 files · ×2 uses

```ts
export function formulaSource(tex: string, isDisplay: boolean): string
```

The formula as it is written, so what is copied before KaTeX is there is right too.

<a id="interface-katexIfLoaded"></a>

**`katexIfLoaded`** · `src/frontend/components/content/markdown/katex.ts:13` · constant · ×1 files · ×1 uses

```ts
export const katexIfLoaded
```

KaTeX if it is loaded already.

<a id="interface-loadKatex"></a>

**`loadKatex`** · `src/frontend/components/content/markdown/katex.ts:15-25` · function · ×1 files · ×1 uses

```ts
export function loadKatex(): Promise<Katex>
```

<a id="interface-useKatex"></a>

**`useKatex`** · `src/frontend/components/content/markdown/katex.ts:35-37` · function · ×1 files · ×2 uses

```ts
export function useKatex(): Katex | null
```

KaTeX once it is loaded, which the first caller starts.
