// The `show_plot` tool of gigachad's MCP tool server: a named, interactive Plotly figure in the thread.
// - The figure comes from a script, run by the backend in its disposable sandbox (`POST /plots`), or from a figure file
//   of the working directory, read once: the plot shows what it held then
// - Publishes a UI-only part `{title, script, figure}` (`lib.threads.thread_ui_parts` `PLOT_TOOL`, `ThreadWidgets.tsx`)
// - `show: false` publishes nothing and answers the plot as an image (`POST /plots/image`), by which its agent improves it
// - `show: true` publishes the figure its session drew as a draft from the same script or file, without running it again: with
//   random numbers or the time in it, a second run would draw a plot its agent has not seen
// - Any other version stays a draft, also when its call says `show: true` or nothing: refusing it cost its agent a call more
// - A chat (role `chat`) passes only a script and gets the shown plot as the result's structured content
// - A failed script answers its error, so the agent repairs it itself; nothing is shown then
// - The description holds the owner's rules for a plot's style: change their wording only on the owner's word
import { createHash } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import type { Json } from "harness-bridge";
import type { Tool, ToolListing, ToolResult } from "harness-bridge/tools";
import { isRecord } from "../json.ts";
import { BackendError } from "./backend.ts";
import type { ToolFactory } from "./deps.ts";
import { CHAT_ROLE } from "./chatTools.ts";
import { workspaceFile } from "./preview.ts";

const TOOL_NAME = "show_plot";
const MAX_TITLE_LENGTH = 80;
/** A larger figure is refused: the page draws it whole and a saved one is a document. */
const MAX_FIGURE_BYTES = 8 * 1024 * 1024;
const HTTP_UNPROCESSABLE = 422;
/** Figures of drafts kept over all sessions; an older one has to be drawn again. */
const MAX_DRAFT_BYTES = 64 * 1024 * 1024;

/** Left out for chats, which have no working directory. */
const PROJECT_DATA_HINT = ` For the project's own data, write the figure with fig.write_json("<name>.plot.json") in your working directory and pass \`file\`.`;

const DESCRIPTION = `Show the user an interactive Plotly figure in the chat, under a name they can save it by.

The user is a visual learner and wants to understand a new concept. Optimize for visual understanding

- Write a self-contained Python script that creates a visually appealing didactic Plotly figure for the user's request.
- Prefer well-behaved, nontrivial examples with meaningful spatial structure. This creates illustrative examples.
- Never use unnecessary symmetry, singularities, extreme values, or discontinuities in illustrative examples unless they are essential to the concept.
- Optimize the plot for visual understanding and visual appeal.

# Available dependencies
numpy, plotly, polars. No pandas: plotly.express takes a polars DataFrame, never bare arrays. The script runs in a sandbox without your files, network or secrets.${PROJECT_DATA_HINT}

# Figure design
- Use color schemes consistently across related panels.
- For unrelated panels, use distinct, complementary colors.
- Center titles and give the main title slightly more emphasis.
- Ensure sufficient spacing between text and plots, avoid excessive whitespace.
- For central variables, formulas, and values use clean, MathJax-safe LaTeX.
- For related views, use consistent ranges, aspect ratios, and visual encoding.
- Use concise titles/descriptions and readable axis labels with units where relevant.
- Use subplots when they make a comparison/concept-decomposition clearer.
- Do not mix unrelated color scales unless required by the data.
- Never hardcode the page background, because the host provides theme-aware background and typography.

# Script and output
- Assign the final figure to fig.
- Add concise imperative comments where appropriate for improving understandability for the user.
- End with print(fig.to_json()) and print nothing else.

# Draft first
- Call with \`show: false\` first: only you get the plot, as an image. Look at it critically and improve the script for visual appeal and for didactic, explanatory quality: does it make the concept click, is every label readable, does nothing overlap, do colors carry meaning?
- Repeat until you would be proud to teach with it, then call with \`show: true\` and exactly that last draft. The user sees only that one.

# After it is shown
Give an extremely concise companion explanation: explain how the underlying concept works and how the graphic encodes that mechanism. Make the graphic easier to grasp. Do not explain every little detail - focus on what's important for the user to understand. Use layered, skimmable layout with clean markdown-flavored latex. Do not explain code or restate the visible chart.`;

const refusal = (text: string): ToolResult => ({ text, isError: true });

type Figure = { [key: string]: Json };

function isFigure(value: unknown): value is Figure {
  return isRecord(value) && Array.isArray(value.data);
}

function parsedFigure(text: string): Figure | undefined {
  try {
    const value: unknown = JSON.parse(text);
    return isFigure(value) ? value : undefined;
  } catch {
    return undefined;
  }
}

export const plotTools: ToolFactory = (deps) => {
  const drafts = new Map<string, { figure: Figure; bytes: number }>();
  let draftBytes = 0;

  function forgetDraft(key: string): void {
    draftBytes -= drafts.get(key)?.bytes ?? 0;
    drafts.delete(key);
  }

  function rememberDraft(key: string, figure: Figure, bytes: number): void {
    forgetDraft(key);
    drafts.set(key, { figure, bytes });
    draftBytes += bytes;
    for (const oldest of drafts.keys()) {
      if (draftBytes <= MAX_DRAFT_BYTES) break;
      forgetDraft(oldest);
    }
  }

  async function draft(figure: Figure, isShowAsked: boolean, signal: AbortSignal): Promise<ToolResult> {
    try {
      const { data } = await deps.requestBackend<{ data: string }>("POST", "/plots/image", { body: { figure }, signal });
      const text = isShowAsked
        ? "Not shown to the user yet: you had not seen this version, here it is as your draft. If it is good, call again with `show: true` and exactly this version, else improve it."
        : "Your draft, not shown to the user yet. Improve it, or call again with `show: true` and exactly this version.";
      return { text, images: [{ data, mimeType: "image/png" }] };
    } catch (error) {
      if (!(error instanceof BackendError)) throw error;
      return { text: `The script works, but no image of it could be drawn: ${error.message}\nThat is a fault of gigachad, not of the script: do not look for another way to draw it. Call again with \`show: true\` and tell the user that you have not seen the plot.` };
    }
  }

  const title = { type: "string", description: "Short name that says what the plot shows" };
  const show = { type: "boolean", description: "false: a draft only you see, as an image. true: the finished plot, shown to the user" };
  const listing: ToolListing = {
    description: DESCRIPTION,
    inputSchema: {
      type: "object",
      properties: {
        title,
        script: { type: "string", description: "The Python script; pass either this or `file`" },
        file: { type: "string", description: "A figure as Plotly JSON, relative to the working directory or absolute inside it" },
        show,
      },
      required: ["title", "show"],
      additionalProperties: false,
    },
  };
  const chatListing: ToolListing = {
    description: DESCRIPTION.replace(PROJECT_DATA_HINT, ""),
    inputSchema: {
      type: "object",
      properties: { title, script: { type: "string", description: "The Python script" }, show },
      required: ["title", "script", "show"],
      additionalProperties: false,
    },
  };
  const tool: Tool = {
    name: TOOL_NAME,
    ...listing,
    listingFor: (role) => (role === CHAT_ROLE ? chatListing : listing),
    async call(input, { session, role, signal }): Promise<ToolResult> {
      const title = typeof input.title === "string" ? input.title.trim().slice(0, MAX_TITLE_LENGTH) : "";
      const script = typeof input.script === "string" && input.script.trim() ? input.script : null;
      const file = typeof input.file === "string" && input.file ? input.file : null;
      if (!title) return refusal("Pass a non-empty `title`.");
      if (role === CHAT_ROLE && file !== null) return refusal("A chat has no working directory: pass `script`.");

      let source: string;
      if (script !== null && file === null) {
        source = script;
      } else if (file !== null && script === null) {
        const found = await workspaceFile(deps, session, file);
        if (!("path" in found)) return found;
        if ((await stat(found.path)).size > MAX_FIGURE_BYTES) return tooLarge();
        source = await readFile(found.path, "utf8");
      } else {
        return refusal("Pass either `script` or `file`.");
      }

      const draftKey = createHash("sha256").update(JSON.stringify([session, source])).digest("hex");
      const isShowAsked = input.show === true;
      const seen = isShowAsked ? drafts.get(draftKey) : undefined;
      if (seen) {
        // A chat is no thread that could hold a part: its caller draws the figure from the result
        if (role === CHAT_ROLE) return { text: `Shown to the user as "${title}".`, structured: { title, script, figure: seen.figure } };
        await deps.publishUiPart({ session, role, tool: TOOL_NAME, at: new Date().toISOString(), content: { title, script, figure: seen.figure } }, { isThreadRequired: true });
        return { text: `Shown to the user as "${title}".` };
      }

      let figure: Figure | undefined;
      if (script === null) {
        figure = parsedFigure(source);
        if (!figure) return refusal(`${file} holds no Plotly figure. Write it with fig.write_json.`);
      } else {
        try {
          figure = await deps.requestBackend<Figure>("POST", "/plots", { body: { script }, signal });
        } catch (error) {
          if (error instanceof BackendError && error.status === HTTP_UNPROCESSABLE) return refusal(`The plot was not drawn, fix the script and call again.\n${error.message}`);
          throw error;
        }
      }
      const bytes = Buffer.byteLength(JSON.stringify(figure));
      if (bytes > MAX_FIGURE_BYTES) return tooLarge();
      const answer = await draft(figure, isShowAsked, signal);
      rememberDraft(draftKey, figure, bytes);
      return answer;
    },
  };
  return [tool];
};

function tooLarge(): ToolResult {
  return refusal(`The figure is larger than ${MAX_FIGURE_BYTES / 1024 / 1024} MB. Draw fewer points.`);
}
