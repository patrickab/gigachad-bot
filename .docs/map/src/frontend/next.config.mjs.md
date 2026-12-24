# `src/frontend/next.config.mjs`

Build and dev-server configuration of the web frontend, exported as static files without a Node server.

A build writes plain files to `out/`, which the browser deployment and the desktop app both use. Much of the file teaches the two bundlers to handle the Jupyter notebook libraries, which were written for a different webpack setup.

Consumes:
- `NEXT_PUBLIC_BASE_PATH`, the path a factory preview is served under
- The PDF worker and the connection-routing WebAssembly file in `node_modules`

Provides:
- A static export in `out/`
- The PDF worker and `libavoid.wasm` copied into `public/` each time Next loads this config

Invariants:
- Library workarounds exist twice, in `turbopack` for development and `webpack` for builds; a fix goes into both
- The PDF worker is resolved from react-pdf, so its version matches the one react-pdf uses

Facts:
- Static export refuses server features such as rewrites, route handlers and cookies, in development too
- The runtime files are copied here instead of in an npm script because a factory preview starts Next directly
- Development renders the app in the browser only, through a separate entry component, so the app is compiled once instead of twice
- The Rust React compiler is on in development only: webpack builds refuse the flag
- The webpack plugins must come from Next's own webpack instance; a second copy breaks every module
- Plotly is aliased to its prebuilt file, otherwise the notebook bundles a second, older copy from source
- If hot updates panic with "Cell ... no longer exists", delete `.next/dev/cache`

## Directory

- [`src/frontend/`](../frontend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/next.config.mjs:107-110` |

<a id="interface-default"></a>

**`default`** · `src/frontend/next.config.mjs:107-110` · function · ×0 files · ×0 uses

```js
export default function config(phase)
```
