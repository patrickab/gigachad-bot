# `src/frontend/app/_components/AppEntry.dev.tsx`

Development stand-in for the app entry that renders the app in the browser only.

The dev server then compiles the app once instead of a second time for a server render, which saves work on every edit and memory. An alias in `next.config.mjs` puts it in place of `AppEntry.tsx` under `next dev`; a build never loads it.

Consumes:
- The dev-only alias in `next.config.mjs`
- The real app entry, `AppEntry.tsx`

Provides:
- The same `AppEntry` export as the real entry, without a server render

Invariants:
- It imports the real entry by relative path: the alias catches only `@/app/_components/AppEntry`, so that path would lead back to this file

Facts:
- Errors that occur only in the server render do not show under `next dev`; `next build` checks the prerendered page

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/AppEntry.tsx`](AppEntry.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppEntry`](#interface-AppEntry) | constant | ×0 | ×0 | Relative: the dev alias would turn the `@/` path back into this file | `src/frontend/app/_components/AppEntry.dev.tsx:7` |

<a id="interface-AppEntry"></a>

**`AppEntry`** · `src/frontend/app/_components/AppEntry.dev.tsx:7` · constant · ×0 files · ×0 uses

```tsx
export const AppEntry
```

Relative: the dev alias would turn the `@/` path back into this file
