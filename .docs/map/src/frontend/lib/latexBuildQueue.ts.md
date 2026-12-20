# `src/frontend/lib/latexBuildQueue.ts`

Serializes LaTeX builds: one at a time, extra triggers during a build collapse into one follow-up (used by…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/hooks/useLatexBuild.ts`](../hooks/useLatexBuild.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createBuildQueue`](#interface-createBuildQueue) | function | ×1 | ×1 | Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished. | `src/frontend/lib/latexBuildQueue.ts:9-30` |

<a id="interface-createBuildQueue"></a>

**`createBuildQueue`** · `src/frontend/lib/latexBuildQueue.ts:9-30` · function · ×1 files · ×1 uses

```ts
export function createBuildQueue(build: () => Promise<void>): () => Promise<void>
```

Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished.

- A trigger during a build asks for exactly one more build after it, however many arrive
- `build` must not throw
