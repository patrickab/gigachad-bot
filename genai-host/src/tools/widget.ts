// The `show_widget` tool: shows the user an HTML page beside the thread, which the agent can later change by exact
// text replacements.
import { isRecord } from "../json.ts";
import type { SessionId } from "harness-bridge";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { BackendError, threadPath } from "./backend.ts";
import type { ToolFactory } from "./deps.ts";
import { applyEdits, EditRefused, EDITS_SCHEMA, readEdits } from "./edits.ts";

const TOOL_NAME = "show_widget";
const HTTP_NOT_FOUND = 404;
// Every open view of the thread loads its widgets
const MAX_HTML_BYTES = 512 * 1024;
const MAX_TITLE_LENGTH = 80;

/** `widget` is the page's id in the thread. */
export type Widget = { widget: string; title: string; html: string };

class WidgetRefused extends Error {}

function readTitle(value: unknown): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || !value.trim()) throw new WidgetRefused("`title` must be a non-empty text.");
  return value.trim().slice(0, MAX_TITLE_LENGTH);
}

export const widgetTools: ToolFactory = ({ publishUiPart, requestBackend }) => {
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
