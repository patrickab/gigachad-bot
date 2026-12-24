# `genai-host/src/tools/widget.ts`

The agent tool that shows the user a small HTML page beside the chat, such as a chart or mock-up, and edits it.

Every version of a page is stored in the thread and the newest one is shown. An edit sends only exact text replacements, so the agent need not send the whole page again.

Consumes:
- The host's widget store, which keeps versions through the backend

Provides:
- New pages and changes to shown ones; the model gets back one line with the page's id

Invariants:
- Each replaced text must occur exactly once in the page, otherwise nothing is changed
- A page over 512 KiB is refused, because every open view of the thread loads its pages

Facts:
- The page is untrusted and is not cleaned here: the frontend's frame and the backend's page route keep it away from the app
- Edits apply in order, each to the result of the one before

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`widgetTools`](#interface-widgetTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/widget.ts:45-106` |
| [`applyEdits`](#interface-applyEdits) | function | ×0 | ×0 | `html` with every edit applied in order; each `old` must occur exactly once. | `genai-host/src/tools/widget.ts:28-37` |

<a id="interface-widgetTools"></a>

**`widgetTools`** · `genai-host/src/tools/widget.ts:45-106` · constant · ×1 files · ×1 uses

```ts
export const widgetTools: ToolFactory
```

<a id="interface-applyEdits"></a>

**`applyEdits`** · `genai-host/src/tools/widget.ts:28-37` · function · ×0 files · ×0 uses

```ts
export function applyEdits(html: string, edits: readonly Edit[]): string
```

`html` with every edit applied in order; each `old` must occur exactly once.
