# `src/frontend/features/plugins/hostApi.ts`

Defines what a plugin's React page can import from the app, and runs the page's compiled code.

A plugin's `page.tsx` is compiled by the backend and executed inside the app. Through the module `gigachad` it reaches its own backend actions and a few app components; the skill `skills/gigachad-plugin` documents that module for plugin authors.

Consumes:
- The page's code as CommonJS, compiled by the backend
- The backend's plugin action calls for one project and plugin

Provides:
- The importable modules: React, its JSX runtime and `gigachad`
- Action results shared by all components asking for the same action and input, and a refresh of all shown ones
- An error naming the module when a page imports anything else, or has no component as default export

Invariants:
- The exports of `gigachad` are a contract with every written plugin: add, never rename
- Changes during a read lead to one read after it, if the action is still shown; a burst that outlasts that read costs another one

State:
- Action results are held per open page in its host and are gone when the page is loaded again

Facts:
- The code runs with the app's full rights and no setting changes that: only HTML pages are sandboxed
- The last result stays available while it is read again and when that fails
- Results are shared by the JSON text of the input, so the same fields in another order are read separately
- An action nobody shows is not refreshed

## Directory

- [`src/frontend/features/plugins/`](../plugins.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/DataTable.tsx`](../../components/ui/DataTable.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/plugins/HtmlPage.tsx`](HtmlPage.tsx.md)
- [`src/frontend/features/plugins/PluginTab.tsx`](PluginTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PluginHost`](#interface-PluginHost) | interface | ×2 | ×2 |  | `src/frontend/features/plugins/hostApi.ts:65-71` |
| [`createPluginHost`](#interface-createPluginHost) | function | ×1 | ×1 | The app's side of one open page of plugin `name` in project `slug`. | `src/frontend/features/plugins/hostApi.ts:74-98` |
| [`pageComponent`](#interface-pageComponent) | function | ×1 | ×1 | The component `source` (CommonJS, compiled by the backend) exports as default. Throws what the code throws while… | `src/frontend/features/plugins/hostApi.ts:101-110` |
| [`ActionState`](#interface-ActionState) | interface | ×0 | ×0 |  | `src/frontend/features/plugins/hostApi.ts:14-20` |

<a id="interface-PluginHost"></a>

**`PluginHost`** · `src/frontend/features/plugins/hostApi.ts:65-71` · interface · ×2 files · ×2 uses

```ts
export interface PluginHost
```

<a id="interface-createPluginHost"></a>

**`createPluginHost`** · `src/frontend/features/plugins/hostApi.ts:74-98` · function · ×1 files · ×1 uses

```ts
export function createPluginHost(slug: string, name: string): PluginHost
```

The app's side of one open page of plugin `name` in project `slug`.

<a id="interface-pageComponent"></a>

**`pageComponent`** · `src/frontend/features/plugins/hostApi.ts:101-110` · function · ×1 files · ×1 uses

```ts
export function pageComponent(source: string, modules: Record<string, unknown>): React.ComponentType
```

The component `source` (CommonJS, compiled by the backend) exports as default. Throws what the code throws while loading.

<a id="interface-ActionState"></a>

**`ActionState`** · `src/frontend/features/plugins/hostApi.ts:14-20` · interface · ×0 files · ×0 uses

```ts
export interface ActionState
```
