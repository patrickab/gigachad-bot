# `src/frontend/features/plugins`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`HtmlPage.tsx`](plugins/HtmlPage.tsx.md)   | A plugin's `page.html` in the sandboxed frame, with the bridge that lets it call the plugin's actions. |
| [`LazyPlugin.ts`](plugins/LazyPlugin.ts.md) | The plugin tab's entry point for the app shell, loaded on first render so no plugin code is in the start page's bundle. |
| [`PluginTab.tsx`](plugins/PluginTab.tsx.md) | A tab showing one plugin's page: loads it, keeps the plugin running while it is open (`watchPlugin`) and loads it again… |
| [`hostApi.ts`](plugins/hostApi.ts.md)       | What a plugin's `page.tsx` gets from the app: the module `gigachad`, and how its compiled code is run. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/lib/client/`](../lib/client.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPluginTab`](plugins/LazyPlugin.ts.md#interface-LazyPluginTab) | constant | ×1 | ×1 |  | `src/frontend/features/plugins/LazyPlugin.ts:6-9` |

**`LazyPluginTab`** · `src/frontend/features/plugins/LazyPlugin.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPluginTab
```
