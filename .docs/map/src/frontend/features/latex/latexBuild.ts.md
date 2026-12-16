# `src/frontend/features/latex/latexBuild.ts`

Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished.

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imported by

- [`src/frontend/features/latex/useLatexBuild.ts`](useLatexBuild.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createBuildQueue`](#interface-createBuildQueue) | function | ×1 | ×1 | Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished. | `src/frontend/features/latex/latexBuild.ts:7-28` |

<a id="interface-createBuildQueue"></a>

**`createBuildQueue`** · `src/frontend/features/latex/latexBuild.ts:7-28` · function · ×1 files · ×1 uses

```ts
export function createBuildQueue(build: () => Promise<void>): () => Promise<void>
```

Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished.

- A trigger during a build asks for exactly one more build after it, however many arrive
- `build` must not throw
