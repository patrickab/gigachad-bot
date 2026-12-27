// The `show_widget` tool of gigachad's MCP tool server: an HTML page the agent shows the user in the thread's file panel.
// - Every version is a UI-only part of the thread (tool `show_widget`), the newest one is shown; the backend finds it by
//   that tool name (`lib.threads.thread_ui_parts` `WIDGET_TOOL`)
// - An edit replaces exact text of the newest version, so the agent never sends an unchanged page again
// - The page is untrusted: the frontend frames it and the backend serves it without access to the app (`HtmlFrame.tsx`,
//   `routes/threads.py` `get_widget_page`)
// - The model gets one line back, never the page
import { isRecord } from "../json.ts";
import type { SessionId } from "harness-bridge";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { BackendError, threadPath } from "./backend.ts";
import type { ToolFactory } from "./deps.ts";

const TOOL_NAME = "show_widget";
const HTTP_NOT_FOUND = 404;
/** A page beyond it is refused: every open view of the thread loads its widgets. */
const MAX_HTML_BYTES = 512 * 1024;
const MAX_TITLE_LENGTH = 80;

/** One version of a page; `widget` is its id in the thread. */
export type Widget = { widget: string; title: string; html: string };

type Edit = { old: string; new: string };

/** The message of either is the answer the agent repairs its call from. */
class WidgetRefused extends Error {}
export class EditRefused extends Error {}

export const EDITS_SCHEMA = {
  type: "array",
  description: "Exact replacements, applied in order; each `old` must occur exactly once",
  items: { type: "object", properties: { old: { type: "string" }, new: { type: "string" } }, required: ["old", "new"] },
};

export function readEdits(value: unknown): Edit[] {
  const isEdit = (edit: unknown): edit is Edit => isRecord(edit) && typeof edit.old === "string" && edit.old !== "" && typeof edit.new === "string";
  if (!Array.isArray(value) || value.length === 0 || !value.every(isEdit)) {
    throw new EditRefused("`edits` needs at least one {old, new} with a non-empty `old`.");
  }
  return value;
}

/** `text` with every edit applied in order; each `old` must occur exactly once. */
export function applyEdits(text: string, edits: readonly Edit[]): string {
  return edits.reduce((current, edit, index) => {
    const parts = current.split(edit.old);
    if (parts.length !== 2) {
      const reason = parts.length === 1 ? "was not found" : `occurs ${parts.length - 1} times`;
      throw new EditRefused(`Edit ${index + 1}: \`old\` ${reason}, it must match exactly once. Nothing was changed.`);
    }
    return parts.join(edit.new);
  }, text);
}

function readTitle(value: unknown): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || !value.trim()) throw new WidgetRefused("`title` must be a non-empty text.");
  return value.trim().slice(0, MAX_TITLE_LENGTH);
}

export const widgetTools: ToolFactory = ({ publishUiPart, requestBackend }) => {
  /** The newest version, undefined when the thread has no such widget. */
  async function shownWidget(session: SessionId, id: string): Promise<Widget | undefined> {
    try {
      return await requestBackend<Widget>("GET", threadPath(session, `widgets/${encodeURIComponent(id)}`));
    } catch (error) {
      if (error instanceof BackendError && error.status === HTTP_NOT_FOUND) return undefined;
      throw error;
    }
  }

  async function newWidget(html: unknown, title: string | undefined): Promise<Widget> {
    if (typeof html !== "string" || !html.trim() || !title) {
      throw new WidgetRefused("A new widget needs `title` and `html`. To change one, pass its `widget` id and `edits` or `html`.");
    }
    return { widget: crypto.randomUUID().slice(0, 8), title, html };
  }

  async function changedWidget(
    session: SessionId,
    id: string,
    input: { html?: unknown; edits?: unknown },
    title: string | undefined,
  ): Promise<Widget> {
    const current = await shownWidget(session, id);
    if (!current) throw new WidgetRefused(`This thread has no widget ${id}.`);
    if ((input.html === undefined) === (input.edits === undefined)) throw new WidgetRefused("Pass either `edits` or the whole new `html`.");
    if (input.html !== undefined && (typeof input.html !== "string" || !input.html.trim())) throw new WidgetRefused("`html` must be a non-empty text.");
    const html = typeof input.html === "string" ? input.html : applyEdits(current.html, readEdits(input.edits));
    return { widget: id, title: title ?? current.title, html };
  }

  const tool: Tool = {
    name: TOOL_NAME,
    description:
      "Show the user a small HTML page beside the chat: a chart, comparison, diagram, mock-up or calculator that text explains " +
      "worse. Show exactly what the user asked about, with realistic data including edge cases, never a placeholder. " +
      "Pass `title` and a self-contained `html` (inline CSS and JS; https scripts, styles and images load, fetch and " +
      "form posts are blocked, no storage). To change a shown one pass its `widget` id with `edits`: exact replacements of its " +
      "current HTML. The user sees the change at once; do not repeat the content in your answer.",
    inputSchema: {
      type: "object",
      properties: {
        title: { type: "string", description: "Short name shown on the tab and in the chat" },
        html: { type: "string", description: "The whole page" },
        widget: { type: "string", description: "Id of the widget to change" },
        edits: EDITS_SCHEMA,
      },
      additionalProperties: false,
    },
    async call(input, { session }): Promise<ToolResult> {
      try {
        const title = readTitle(input.title);
        const widget = typeof input.widget === "string" && input.widget
          ? await changedWidget(session, input.widget, input, title)
          : await newWidget(input.html, title);
        const bytes = Buffer.byteLength(widget.html, "utf8");
        if (bytes > MAX_HTML_BYTES) throw new WidgetRefused(`The page has ${bytes} bytes, at most ${MAX_HTML_BYTES} are shown.`);
        const part = { session, role: "", tool: TOOL_NAME, at: new Date().toISOString(), content: widget };
        await publishUiPart(part, { isThreadRequired: true });
        return { text: `Shown to the user as "${widget.title}" (widget ${widget.widget}).` };
      } catch (error) {
        const reason = error instanceof Error ? error.message : String(error);
        return { text: error instanceof WidgetRefused || error instanceof EditRefused ? reason : `The widget was not shown: ${reason}`, isError: true };
      }
    },
  };
  return [tool];
};
