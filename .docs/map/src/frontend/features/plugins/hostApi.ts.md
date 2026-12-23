# `src/frontend/features/plugins/hostApi.ts`

What a plugin's `page.tsx` gets from the app: the module `gigachad`, and how its compiled code is run.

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
