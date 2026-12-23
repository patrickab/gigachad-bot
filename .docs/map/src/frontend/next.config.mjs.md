# `src/frontend/next.config.mjs`

Next.js config: static export build, dev server on :2999 with the Jupyter seams for Turbopack and webpack.

No `distDir` is set, so Next's default `.next` applies (in Next 16 `next dev` writes to `.next/dev`, a build to `out/` through export). `experimental.turbopackFileSystemCacheForDev` is false: the Turbopack on-disk dev cache is off because agents' constant edits made it stale.

Consumes:
- NEXT_PUBLIC_BASE_PATH (factory preview base path)

Provides:
- nextConfig with output export, reactCompiler, basePath, allowedDevOrigins, turbopack and webpack blocks; dev entry swap AppEntry.dev.tsx

Invariants:
- A library fix goes into both `turbopack` and `webpack` blocks
- Copies pdf.worker and libavoid.wasm into public/ whenever the config loads

## Directory

- [`src/frontend/`](../frontend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/next.config.mjs:102-105` |

<a id="interface-default"></a>

**`default`** · `src/frontend/next.config.mjs:102-105` · function · ×0 files · ×0 uses

```js
export default function config(phase)
```
