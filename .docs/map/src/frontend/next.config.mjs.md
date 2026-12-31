# `src/frontend/next.config.mjs`

Build and dev-server configuration of the web frontend, exported as static files without a Node server.

A build writes plain files to `out/`, which the browser deployment and the desktop app both use. Turbopack bundles both the build and the dev server; much of the file teaches it to handle the Jupyter notebook libraries, which were written for a webpack setup.

Consumes:
- `NEXT_PUBLIC_BASE_PATH`, the path a factory preview is served under
- The PDF worker, its WebAssembly decoders and the connection-routing WebAssembly file in `node_modules`
- The development backend's address in deploy/addresses.json, outside the frontend folder: a hosted build must include files outside its root directory
- In the development phase only: the machine's tailnet from scripts/machine-settings.sh, which needs bun

Provides:
- A static export in `out/`
- The PDF worker, `pdfjs-wasm` and `libavoid.wasm` copied into `public/` each time Next loads this config
- `process.env.LOCAL_BACKEND_API_BASE`, inlined into the app's code in builds and development

Invariants:
- A library fix goes into the one `turbopack` block, which serves builds and development alike
- The PDF worker is resolved from react-pdf, so its version matches the one react-pdf uses
- A build never asks the machine settings: the hosted one has no bun

Facts:
- A build checks no types: Next would use TypeScript 5.9, which refuses code that 7 accepts, so the `types` step of factory/gates.sh is the only type check
- Without a tailnet in the machine file no other origin may load dev assets; a refused machine file ends the start of `next dev`
- The config asks the machine settings itself because a factory preview starts Next without run-frontend.sh
- Static export refuses server features such as rewrites, route handlers and cookies, in development too
- Turbopack's root is the frontend folder, so app code cannot import deploy/addresses.json itself
- The runtime files are copied here instead of in an npm script because a factory preview starts Next directly
- Development renders the app in the browser only, through a separate entry component, so the app is compiled once instead of twice
- The React compiler runs inside Turbopack in builds and development, in place of some 20 Node helper processes
- Plotly is aliased to its prebuilt file, otherwise the notebook bundles a second, older copy from source
- A dev cache is valid only for its folder and `NEXT_PUBLIC_*` values; if hot updates panic with "Cell ... no longer exists", delete `.next/dev/cache`

## Directory

- [`src/frontend/`](../frontend.md)

## Imports

- [`deploy/addresses.json`](../../deploy/addresses.json.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/next.config.mjs:95-103` |

<a id="interface-default"></a>

**`default`** · `src/frontend/next.config.mjs:95-103` · function · ×0 files · ×0 uses

```js
export default function config(phase)
```
