# `src/frontend`

The app's web frontend: the desktop workspace, the phone UI and shared-link pages, built with Next.js as static files.

It is the part of the system the user sees and works in: chats, coding agents, editors and the screens of the agent factory (background coding tasks). A build produces plain files without a Node server, and both the browser deployment and the native app for Linux, Windows and Android show those same files; the user's data and live updates come from the Python backend.

A page in `app/` gives an address its screen; before the first request the page itself or, for the phone pages, their shared layout (through `features/mobile/MobileClient.tsx`) sets up access to the backend. The page then mounts views from `features/` (on the main page through the app shell in `app/_components/`), which hold the screens' behaviour and are put together from the shared `components/`, `hooks/` and `contexts/`. Screens read, change and follow backend data through the data layer in `lib/client`, which keeps one shared copy of values that several views show; the notebook editor, Neovim and the terminal open their own connections at addresses from it. The root layout's inline scripts run ahead of all this: they open the phone UI on a phone that chose it, show the stored theme before the first paint and link the backend's theme stylesheet without waiting for it. Most TypeScript types of the backend's data are generated from its API schema, so a schema change there has to be regenerated here; the types of agent events in `lib/domain/threads.ts` are derived from harness-bridge's contract (harness-bridge is the package that runs coding agents), and those of most factory answers are copied by a script into `lib/factory-answers`.

## Boundaries

- Features import each other only where the lint rules list the pair; any other import between folders fails lint unless a policy allows it (`eslint.config.mjs`)
- Shared folders never import from `features/`, and `packages/` imports the app's modules only in its tests (`eslint.config.mjs`)
- App code reaches the data layer `lib/client` only through its entry, except that `lib/domain` imports the generated schema types, as types; outside its tests the layer stays free of React and of page globals such as `window` and `localStorage` (`eslint.config.mjs`)
- Only `lib/platform` may use Tauri, the native app's interface, and only `features/notebook` the Jupyter libraries (`eslint.config.mjs`)
- No Next.js server features such as rewrites, route handlers or cookies: the static export refuses them, in development too (`next.config.mjs`)
- Panels loaded on demand are not imported statically, apart from type imports, tests, the panels themselves and `features/factory/TaskView.tsx` (`eslint.config.mjs`)

## Where to change

- Let one feature use another, or change which folders may import which: `src/frontend/eslint.config.mjs`
- Work around a library that breaks in the bundle (the fix goes into the `turbopack` block): `src/frontend/next.config.mjs`
- Add an import alias (type check and, for runtime code, tests each need it): `src/frontend/tsconfig.json`, `src/frontend/vitest.config.ts`
- Follow a changed backend API: regenerate the types, then adapt the calls: `src/frontend/lib/client`, `src/frontend/package.json`
- Supply a browser function tests lack, or reset more state between tests: `src/frontend/vitest.setup.ts`
- Change theme colours or what happens before the first paint: `src/frontend/app`, `src/frontend/lib/clientSetup.ts`, `src/frontend/lib/settings/phoneStart.ts`, `src/frontend/lib/theme/customTheme.ts`, `src/frontend/lib/theme/startupTheme.ts`

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`app/`](frontend/app.md)                              | The web frontend's pages by address: the main app, the phone UI, the presentation window and share links. |
| [`components/`](frontend/components.md)                | Building blocks shared by all screens of the web app: general interface parts, content viewers and diagram parts. |
| [`contexts/`](frontend/contexts.md)                    | State the parts of the desktop workspace share: projects, settings, the current tab and undoable deletions. |
| [`features/`](frontend/features.md)                    | The web app's screens and tools, one directory per feature: chat, coding agents, editors, phone UI and more. |
| [`hooks/`](frontend/hooks.md)                          | Reusable React hooks of the web frontend: loading, saving, following files, input handling and measuring for any screen. |
| [`lib/`](frontend/lib.md)                              | The web frontend's shared code below its screens: backend access, data types, settings, file and drawing helpers. |
| [`packages/`](frontend/packages.md)                    | Holds the web frontend's libraries: the shared display of conversations with a model and the app's animated background. |
| [`public/`](frontend/public.md)                        | Static files served as they are: the app's icons and the manifest that installs the phone UI. |
| [`.npmrc`](frontend/.npmrc.md)                         | npm install policy of the web frontend: no dependency install scripts, only releases at least 7 days old. |
| [`AGENTS.md`](frontend/AGENTS.md.md)                   | Tells coding agents to read the installed Next.js version's own docs before writing frontend code. |
| [`CLAUDE.md`](frontend/CLAUDE.md.md)                   | Points Claude at the frontend's shared agent instructions in AGENTS.md. |
| [`css-escape.d.ts`](frontend/css-escape.d.ts.md)       | Type declaration for the `css.escape` package, which ships none. |
| [`eslint.config.mjs`](frontend/eslint.config.mjs.md)   | Lint rules of the web frontend, including which folders may import from which. |
| [`mathjax.d.ts`](frontend/mathjax.d.ts.md)             | Lets TypeScript accept the import of MathJax's prebuilt SVG bundle, which is declared here without types. |
| [`next.config.mjs`](frontend/next.config.mjs.md)       | Build and dev-server configuration of the web frontend, exported as static files without a Node server. |
| [`package.json`](frontend/package.json.md)             | Package manifest of the web frontend: its dependencies and the dev, build, lint, test and API type commands. |
| [`postcss.config.mjs`](frontend/postcss.config.mjs.md) | Turns on Tailwind CSS for the frontend's stylesheets, as the only PostCSS plugin. |
| [`tsconfig.json`](frontend/tsconfig.json.md)           | TypeScript settings of the web frontend, including the import aliases for in-repo packages. |
| [`vitest.config.ts`](frontend/vitest.config.ts.md)     | Configures the frontend's unit tests: simulated browser, workers shared between test files, compile cache, aliases. |
| [`vitest.runner.ts`](frontend/vitest.runner.ts.md)     | Test runner that lets frontend test files share a worker by undoing what each file changed before the next. |
| [`vitest.setup.ts`](frontend/vitest.setup.ts.md)       | Prepares every frontend test: sets up the data layer, refuses connections, settles animations, resets shared state |

## Entry points

- [`src/frontend/package.json`](frontend/package.json.md) — The web frontend's commands: dev server, static build, lint, tests, API type generation

## Imports from

- [`deploy/`](../deploy.md)
- [`packages/harness-bridge/src/`](../packages/harness-bridge/src.md)
- [`packages/memory-store/ts/repo_map/notes/`](../packages/memory-store/ts/repo_map/notes.md)
- [`packages/memory-store/ts/repo_map/visualize/`](../packages/memory-store/ts/repo_map/visualize.md)
- [`src/c4/`](c4.md)

## Imported by

- [`packages/memory-store/apps/repo-map-explorer/page/`](../packages/memory-store/apps/repo-map-explorer/page.md)
- [`packages/memory-store/ts/repo_map/visualize/`](../packages/memory-store/ts/repo_map/visualize.md)
- [`packages/memory-store/ts/repo_map/visualize/client/`](../packages/memory-store/ts/repo_map/visualize/client.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`$`](frontend/lib/repo-map/dom.ts.md#interface-$) | function | ×4 | ×37 | Only for elements that are sure to exist: a missing one is not reported. | `src/frontend/lib/repo-map/dom.ts:4-6` |
| [`escapeHtml`](frontend/lib/repo-map/nodes.ts.md#interface-escapeHtml) | function | ×4 | ×31 | Safe as HTML text and as a quoted attribute value. | `src/frontend/lib/repo-map/nodes.ts:53-55` |
| [`insertHtml`](frontend/lib/repo-map/dom.ts.md#interface-insertHtml) | function | ×4 | ×19 | The one place HTML reaches the DOM: every string in `html` must be escaped, and markdown sanitised, before. | `src/frontend/lib/repo-map/dom.ts:9-12` |
| [`ROOT_ID`](frontend/lib/repo-map/nodes.ts.md#interface-ROOT_ID) | constant | ×3 | ×5 |  | `src/frontend/lib/repo-map/nodes.ts:6` |
| [`STATE_LABELS`](frontend/lib/repo-map/nodes.ts.md#interface-STATE_LABELS) | constant | ×3 | ×4 |  | `src/frontend/lib/repo-map/nodes.ts:37-42` |
| [`directoryId`](frontend/lib/repo-map/nodes.ts.md#interface-directoryId) | function | ×3 | ×10 |  | `src/frontend/lib/repo-map/nodes.ts:8-10` |
| [`STATE_ORDER`](frontend/lib/repo-map/nodes.ts.md#interface-STATE_ORDER) | constant | ×2 | ×4 | What needs attention first. | `src/frontend/lib/repo-map/nodes.ts:28` |
| [`OWN_WHEEL_ATTRIBUTE`](frontend/lib/wheelGestures.ts.md#interface-OWN_WHEEL_ATTRIBUTE) | constant | ×1 | ×1 | Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the zoom of a desktop app alone. | `src/frontend/lib/wheelGestures.ts:5` |
| [`PreparedEntry`](frontend/lib/repo-map/palette-lib.ts.md#interface-PreparedEntry) | interface | ×1 | ×3 | An entry with what every query compares, so that it is computed once. | `src/frontend/lib/repo-map/palette-lib.ts:31-41` |
| [`STATE_COLORS`](frontend/lib/repo-map/nodes.ts.md#interface-STATE_COLORS) | constant | ×1 | ×1 |  | `src/frontend/lib/repo-map/nodes.ts:30-35` |
| [`SearchResult`](frontend/lib/repo-map/palette-lib.ts.md#interface-SearchResult) | interface | ×1 | ×1 |  | `src/frontend/lib/repo-map/palette-lib.ts:20-28` |
| [`TreeEntry`](frontend/lib/repo-map/sidebar-lib.ts.md#interface-TreeEntry) | interface | ×1 | ×1 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` |
| [`TreeRow`](frontend/lib/repo-map/sidebar-lib.ts.md#interface-TreeRow) | interface | ×1 | ×5 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` |
| [`ancestorIds`](frontend/lib/repo-map/nodes.ts.md#interface-ancestorIds) | function | ×1 | ×2 | The directories above `id`, outermost first; [] for the root. | `src/frontend/lib/repo-map/nodes.ts:21-25` |
| [`buildTree`](frontend/lib/repo-map/sidebar-lib.ts.md#interface-buildTree) | function | ×1 | ×1 | Answers the root; throws for a graph without one or with a node whose directory is missing. | `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` |
| [`mountCanvas`](frontend/lib/repo-map/canvas.ts.md#interface-mountCanvas) | function | ×1 | ×1 | Draws the map into `region`, which needs a position. Returns what removes it again. | `src/frontend/lib/repo-map/canvas.ts:170-1093` |
| [`parentId`](frontend/lib/repo-map/nodes.ts.md#interface-parentId) | function | ×1 | ×1 | The id of the directory directly holding `id` (a node id or a path); null for the root. | `src/frontend/lib/repo-map/nodes.ts:13-18` |
| [`prepareSearch`](frontend/lib/repo-map/palette-lib.ts.md#interface-prepareSearch) | function | ×1 | ×2 |  | `src/frontend/lib/repo-map/palette-lib.ts:67-69` |
| [`rankEntries`](frontend/lib/repo-map/palette-lib.ts.md#interface-rankEntries) | function | ×1 | ×1 | Best first; none for a query without words. | `src/frontend/lib/repo-map/palette-lib.ts:72-82` |
| [`resultRowHtml`](frontend/lib/repo-map/palette-lib.ts.md#interface-resultRowHtml) | function | ×1 | ×1 | `state` is null for an id the graph does not hold. | `src/frontend/lib/repo-map/palette-lib.ts:243-257` |
| [`visibleRows`](frontend/lib/repo-map/sidebar-lib.ts.md#interface-visibleRows) | function | ×1 | ×1 | The root, then depth-first the children of every open directory. | `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` |

**`$`** · `src/frontend/lib/repo-map/dom.ts:4-6` · function · ×4 files · ×37 uses

```ts
export function $(selector: string, root: ParentNode = document): HTMLElement
```

Only for elements that are sure to exist: a missing one is not reported.

**`escapeHtml`** · `src/frontend/lib/repo-map/nodes.ts:53-55` · function · ×4 files · ×31 uses

```ts
export function escapeHtml(value: string): string
```

Safe as HTML text and as a quoted attribute value.

**`insertHtml`** · `src/frontend/lib/repo-map/dom.ts:9-12` · function · ×4 files · ×19 uses

```ts
export function insertHtml(element: HTMLElement, html: string): void
```

The one place HTML reaches the DOM: every string in `html` must be escaped, and markdown sanitised, before.

**`ROOT_ID`** · `src/frontend/lib/repo-map/nodes.ts:6` · constant · ×3 files · ×5 uses

```ts
export const ROOT_ID
```

**`STATE_LABELS`** · `src/frontend/lib/repo-map/nodes.ts:37-42` · constant · ×3 files · ×4 uses

```ts
export const STATE_LABELS: Readonly<Record<FileState, string>>
```

**`directoryId`** · `src/frontend/lib/repo-map/nodes.ts:8-10` · function · ×3 files · ×10 uses

```ts
export function directoryId(directoryPath: string): string
```

**`STATE_ORDER`** · `src/frontend/lib/repo-map/nodes.ts:28` · constant · ×2 files · ×4 uses

```ts
export const STATE_ORDER: readonly FileState[]
```

What needs attention first.

**`OWN_WHEEL_ATTRIBUTE`** · `src/frontend/lib/wheelGestures.ts:5` · constant · ×1 files · ×1 uses

```ts
export const OWN_WHEEL_ATTRIBUTE
```

Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the zoom of a desktop app alone.

**`PreparedEntry`** · `src/frontend/lib/repo-map/palette-lib.ts:31-41` · interface · ×1 files · ×3 uses

```ts
export interface PreparedEntry
```

An entry with what every query compares, so that it is computed once.

**`STATE_COLORS`** · `src/frontend/lib/repo-map/nodes.ts:30-35` · constant · ×1 files · ×1 uses

```ts
export const STATE_COLORS: Readonly<Record<FileState, string>>
```

**`SearchResult`** · `src/frontend/lib/repo-map/palette-lib.ts:20-28` · interface · ×1 files · ×1 uses

```ts
export interface SearchResult
```

**`TreeEntry`** · `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` · interface · ×1 files · ×1 uses

```ts
export interface TreeEntry
```

**`TreeRow`** · `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` · interface · ×1 files · ×5 uses

```ts
export interface TreeRow
```

**`ancestorIds`** · `src/frontend/lib/repo-map/nodes.ts:21-25` · function · ×1 files · ×2 uses

```ts
export function ancestorIds(id: string): string[]
```

The directories above `id`, outermost first; [] for the root.

**`buildTree`** · `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` · function · ×1 files · ×1 uses

```ts
export function buildTree(graph: MapGraph): TreeEntry
```

Answers the root; throws for a graph without one or with a node whose directory is missing.

**`mountCanvas`** · `src/frontend/lib/repo-map/canvas.ts:170-1093` · function · ×1 files · ×1 uses

```ts
export function mountCanvas(region: HTMLElement, app: CanvasHost, { hasFitKey = false }: CanvasOptions = {}): () => void
```

Draws the map into `region`, which needs a position. Returns what removes it again.

**`parentId`** · `src/frontend/lib/repo-map/nodes.ts:13-18` · function · ×1 files · ×1 uses

```ts
export function parentId(id: string): string | null
```

The id of the directory directly holding `id` (a node id or a path); null for the root.

**`prepareSearch`** · `src/frontend/lib/repo-map/palette-lib.ts:67-69` · function · ×1 files · ×2 uses

```ts
export function prepareSearch(entries: readonly SearchEntry[]): PreparedEntry[]
```

**`rankEntries`** · `src/frontend/lib/repo-map/palette-lib.ts:72-82` · function · ×1 files · ×1 uses

```ts
export function rankEntries(prepared: readonly PreparedEntry[], query: string, limit = Number.POSITIVE_INFINITY): SearchResult[]
```

Best first; none for a query without words.

**`resultRowHtml`** · `src/frontend/lib/repo-map/palette-lib.ts:243-257` · function · ×1 files · ×1 uses

```ts
export function resultRowHtml(result: SearchResult, state: FileState | null, rowIndex: number, rowId: string): string
```

`state` is null for an id the graph does not hold.

**`visibleRows`** · `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` · function · ×1 files · ×1 uses

```ts
export function visibleRows(root: TreeEntry, openIds: ReadonlySet<string>): TreeRow[]
```

The root, then depth-first the children of every open directory.
