# `genai-host/src/tools/widget.ts`

The agent tool that shows the user a small HTML page beside the chat, such as a chart or mock-up, and edits it.

Every version of a page is stored in the thread and the newest one is shown. An edit sends only exact text replacements, so the agent need not send the whole page again.

Consumes:
- The host's publishing of UI-only parts, which stores a version in the thread
- The backend's widget route, for the newest version an edit starts from

Provides:
- New pages and changes to shown ones; the model gets back one line with the page's id

Invariants:
- Each replaced text must occur exactly once in the page, otherwise nothing is changed
- A page over 512 KiB is refused, because every open view of the thread loads its pages
- The tool's name must equal the one the backend finds widgets by (`WIDGET_TOOL` in lib.threads.thread_ui_parts)

Facts:
- In a session that is no gigachad thread a new page fails as an error result, unlike other UI-only parts, which are dropped
- The page is untrusted and is not cleaned here: the frontend's frame and the backend's page route keep it away from the app
- Edits apply in order, each to the result of the one before

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EDITS_SCHEMA`](#interface-EDITS_SCHEMA) | constant | ×1 | ×2 |  | `genai-host/src/tools/widget.ts:29-33` |
| [`EditRefused`](#interface-EditRefused) | class | ×1 | ×1 |  | `genai-host/src/tools/widget.ts:27` |
| [`applyEdits`](#interface-applyEdits) | function | ×1 | ×1 | `text` with every edit applied in order; each `old` must occur exactly once. | `genai-host/src/tools/widget.ts:44-53` |
| [`readEdits`](#interface-readEdits) | function | ×1 | ×1 |  | `genai-host/src/tools/widget.ts:35-41` |
| [`widgetTools`](#interface-widgetTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/widget.ts:61-129` |
| [`Widget`](#interface-Widget) | type | ×0 | ×0 | One version of a page; `widget` is its id in the thread. | `genai-host/src/tools/widget.ts:21` |

<a id="interface-EDITS_SCHEMA"></a>

**`EDITS_SCHEMA`** · `genai-host/src/tools/widget.ts:29-33` · constant · ×1 files · ×2 uses

```ts
export const EDITS_SCHEMA
```

<a id="interface-EditRefused"></a>

**`EditRefused`** · `genai-host/src/tools/widget.ts:27` · class · ×1 files · ×1 uses

```ts
export class EditRefused extends Error
```

<a id="interface-applyEdits"></a>

**`applyEdits`** · `genai-host/src/tools/widget.ts:44-53` · function · ×1 files · ×1 uses

```ts
export function applyEdits(text: string, edits: readonly Edit[]): string
```

`text` with every edit applied in order; each `old` must occur exactly once.

<a id="interface-readEdits"></a>

**`readEdits`** · `genai-host/src/tools/widget.ts:35-41` · function · ×1 files · ×1 uses

```ts
export function readEdits(value: unknown): Edit[]
```

<a id="interface-widgetTools"></a>

**`widgetTools`** · `genai-host/src/tools/widget.ts:61-129` · constant · ×1 files · ×1 uses

```ts
export const widgetTools: ToolFactory
```

<a id="interface-Widget"></a>

**`Widget`** · `genai-host/src/tools/widget.ts:21` · type · ×0 files · ×0 uses

```ts
export type Widget
```

One version of a page; `widget` is its id in the thread.
