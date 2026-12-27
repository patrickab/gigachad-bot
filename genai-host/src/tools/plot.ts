// The `show_plot` tool of gigachad's MCP tool server: a named, interactive Plotly figure in the thread.
// - The figure comes from a script, run by the backend in its disposable sandbox (`POST /plots`), or from a figure file
//   of the working directory, read once: the plot shows what it held then
// - Publishes a UI-only part `{title, script, figure}` (`lib.threads.thread_ui_parts` `PLOT_TOOL`, `ThreadWidgets.tsx`)
// - A call with a script or file draws a draft: its agent gets the plot as an image (`POST /plots/image`) and its number
// - A call with `draft` shows the user that draft. Neither its script is sent nor the plot drawn again: with random numbers
//   or the time in it, a second run would draw a plot its agent has not seen
// - The user sees the drafts too: a thread draws every image a tool answers, a chat stores it (`lib.assistant.chat_tools`)
// - A chat (role `chat`) passes only a script; a draft's number, title and script and a shown plot are the result's structured content
// - A call with `draft` and `edits` draws a new draft from that one's script with exact text replaced
// - A failed script answers its error and gets a number too, so its agent repairs it by `edits`; it cannot be shown
// - A draft with rotated markers names Plotly's angle: half of the vector fields models drew pointed the wrong way, unnoticed
// - The description holds the owner's rules for a plot's style: change their wording only on the owner's word
import { readFile, stat } from "node:fs/promises";
import type { Json } from "harness-bridge";
import type { Tool, ToolListing, ToolResult } from "harness-bridge/tools";
import { isRecord } from "../json.ts";
import { BackendError } from "./backend.ts";
import type { ToolFactory } from "./deps.ts";
import { CHAT_ROLE } from "./chatTools.ts";
import { applyEdits, EditRefused, EDITS_SCHEMA, hasEdits, readEdits } from "./edits.ts";
import { workspaceFile } from "./preview.ts";

const TOOL_NAME = "show_plot";
const MAX_TITLE_LENGTH = 80;
const DEFAULT_TITLE = "Plot";
/** A larger figure is refused: the page draws it whole and a saved one is a document. */
const MAX_FIGURE_BYTES = 16 * 1024 * 1024;
const HTTP_UNPROCESSABLE = 422;
/** So many scripts in a row that were not drawn, and their agent is told to stop repairing. */
const MAX_REPAIRS = 2;
/** Figures of drafts kept over all sessions; an older one has to be drawn again. */
const MAX_DRAFT_BYTES = 64 * 1024 * 1024;

/** `_WIDTH` and `_ROW_HEIGHT` of `lib.assistant.plot_image`, which draws as large as the chat. */
const DRAWING_WIDTH = 760;
const ROW_HEIGHT = 456;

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
- Always design for light mode: colors that read well on white paper, because plots go into reports. In dark mode the host adapts the colors by itself.
- Never hardcode the page background, because the host provides theme-aware background and typography.

# Script and output
- Assign the final figure to fig. No fig.show() and no print: only the figure is read.
- The chat draws the plot about ${DRAWING_WIDTH} px wide and ${ROW_HEIGHT} px high per row of subplots. Width and height set in the script are ignored.
- The image of a draft with a slider also shows two other positions of it.
- Add concise imperative comments where appropriate for improving understandability for the user.

# Draft first
- Call with \`script\` first: you get the plot as an image, a draft with a number. Look at it critically and improve the script for visual appeal and for didactic, explanatory quality: does it make the concept click, is every label readable, does nothing overlap, do colors carry meaning?
- For small adjustments, pass the draft's number as \`draft\` with \`edits\`: only the text that changes.
- Plots are short and throwaway: throwing a bad one away and starting over with a new \`script\` is often better than editing it until it is good.
- Improve it until you are proud to teach with it, then show the best draft by its number: call with only \`draft\`.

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

/** The name of a plot whose call gave none, from the figure itself: refusing the call would cost sending the script again. */
function figureTitle(figure: Figure): string {
  const title = isRecord(figure.layout) ? figure.layout.title : undefined;
  const text = isRecord(title) ? title.text : title;
  if (typeof text !== "string") return DEFAULT_TITLE;
  const firstLine = text.split(/<br\s*\/?>/i)[0]!.replace(/<[^>]*>/g, "").trim();
  return firstLine.slice(0, MAX_TITLE_LENGTH) || DEFAULT_TITLE;
}

const MARKER_ANGLE_NOTE = "Check the arrows: Plotly's marker.angle is 0 for up and turns clockwise. For a vector (u, v) it is np.degrees(np.arctan2(u, v)), not arctan2(v, u), and without angleref=\"previous\", which adds the direction from the point before. Compare a few arrows in the plot with the field.";

/** What is likely wrong with a drawn figure although nothing failed, for the answer to its draft. */
function noteOn(figure: Figure, image: DraftImage): string {
  const unreadable = "notes" in image && image.notes.length > 0
    ? `Problems in the drawing, to be solved before it is shown: ${image.notes.join(" ")}`
    : "";
  return [unreadable, hasRotatedMarkers(figure) ? MARKER_ANGLE_NOTE : ""].filter(Boolean).join("\n");
}

function hasRotatedMarkers(figure: Figure): boolean {
  return (figure.data as Json[]).some((trace) => {
    const marker = isRecord(trace) ? trace.marker : undefined;
    // One angle for all is a shape, an angle per point a direction
    return isRecord(marker) && typeof marker.angle === "object" && marker.angle !== null;
  });
}

/** A draft's plot as a PNG and what is hard to read in it, or why there is none. */
type DraftImage = { data: string; notes: string[] } | { fault: string };

interface Draft {
  title: string;
  /** Null for a figure file. */
  script: string | null;
  /** Null when the script failed. */
  figure: Figure | null;
  bytes: number;
}

export const plotTools: ToolFactory = (deps) => {
  /** By session, then by number. */
  const drafts = new Map<string, Map<number, Draft>>();
  const lastNumbers = new Map<string, number>();
  /** By session: scripts not drawn since the last one that was. */
  const failures = new Map<string, number>();
  /** Every kept draft, the oldest first. */
  let kept: { session: string; number: number; bytes: number }[] = [];
  let keptBytes = 0;

  function rememberDraft(session: string, draft: Draft): number {
    const number = (lastNumbers.get(session) ?? 0) + 1;
    lastNumbers.set(session, number);
    const ofSession = drafts.get(session) ?? new Map<number, Draft>();
    drafts.set(session, ofSession.set(number, draft));
    kept.push({ session, number, bytes: draft.bytes });
    keptBytes += draft.bytes;
    while (keptBytes > MAX_DRAFT_BYTES) {
      const oldest = kept.shift()!;
      keptBytes -= oldest.bytes;
      drafts.get(oldest.session)?.delete(oldest.number);
    }
    return number;
  }

  function failedDraft(session: string, { title, script }: { title: string; script: string }, reason: string): ToolResult {
    const number = rememberDraft(session, { title, script, figure: null, bytes: Buffer.byteLength(script) });
    const inRow = (failures.get(session) ?? 0) + 1;
    failures.set(session, inRow);
    const advice = inRow < MAX_REPAIRS
      ? `Fix a small mistake with \`draft: ${number}\` and \`edits\`, else start over with a new \`script\`.`
      : `That is failure ${inRow} in a row: stop repairing it, start over with a new, simpler \`script\`.`;
    return refusal(`Draft ${number} was not drawn. ${advice}\n${reason}`);
  }

  /** The figure as a PNG, or why there is none. An error of the figure itself (422) is thrown: the user would see no plot either. */
  async function drawImage(figure: Figure, signal: AbortSignal): Promise<DraftImage> {
    try {
      return await deps.requestBackend<{ data: string; notes: string[] }>("POST", "/plots/image", { body: { figure }, signal });
    } catch (error) {
      if (!(error instanceof BackendError) || error.status === HTTP_UNPROCESSABLE) throw error;
      return { fault: error.message };
    }
  }

  function draftAnswer(number: number, image: DraftImage): ToolResult {
    if ("data" in image) {
      const text = `This is draft ${number}. Show it with \`draft: ${number}\`, adjust it with \`draft: ${number}\` and \`edits\`, or start over with a new \`script\`.`;
      return { text, images: [{ data: image.data, mimeType: "image/png" }] };
    }
    return { text: `This is draft ${number}. The script works, but no image of it could be drawn: ${image.fault}\nThat is a fault of gigachad, not of the script: do not look for another way to draw it. Show it with \`draft: ${number}\` and tell the user that you have not seen the plot.` };
  }

  const title = { type: "string", description: "Short name that says what the plot shows; pass it with the script" };
  const draft = { type: "integer", description: "The number of a draft. Alone: shows it to the user. With `edits`: draws a new draft from it" };
  const edits = { ...EDITS_SCHEMA, description: `${EDITS_SCHEMA.description}. They change the script of \`draft\`, by default the latest` };
  const listing: ToolListing = {
    description: DESCRIPTION,
    inputSchema: {
      type: "object",
      properties: {
        title,
        script: { type: "string", description: "The Python script of a new draft" },
        file: { type: "string", description: "Instead of `script`: a figure as Plotly JSON, relative to the working directory or absolute inside it" },
        draft,
        edits,
      },
      additionalProperties: false,
    },
  };
  const chatListing: ToolListing = {
    description: DESCRIPTION.replace(PROJECT_DATA_HINT, ""),
    inputSchema: {
      type: "object",
      properties: { title, script: { type: "string", description: "The Python script of a new draft" }, draft, edits },
      additionalProperties: false,
    },
  };
  const tool: Tool = {
    name: TOOL_NAME,
    ...listing,
    listingFor: (role) => (role === CHAT_ROLE ? chatListing : listing),
    async call(input, { session, role, signal }): Promise<ToolResult> {
      const title = typeof input.title === "string" ? input.title.trim().slice(0, MAX_TITLE_LENGTH) : "";
      let script = typeof input.script === "string" && input.script.trim() ? input.script : null;
      const file = typeof input.file === "string" && input.file ? input.file : null;
      if (role === CHAT_ROLE && file !== null) return refusal("A chat has no working directory: pass `script`.");

      const ofSession = drafts.get(session) ?? new Map<number, Draft>();
      // Some models fill every field with null
      const asked = input.draft ?? undefined;
      // Some models pass a number as text
      const number = Number(asked ?? NaN);
      let editedTitle = "";
      if (hasEdits(input.edits)) {
        if (script !== null || file !== null) return refusal("Pass either `edits` or a whole new `script` or `file`.");
        const from = asked === undefined ? lastNumbers.get(session) : number;
        const edited = from === undefined ? undefined : ofSession.get(from);
        if (!edited) return refusal(missingDraft(asked, [...ofSession.keys()]));
        if (edited.script === null) return refusal(`Draft ${from} was drawn from a file: write the file again and pass \`file\`.`);
        try {
          script = applyEdits(edited.script, readEdits(input.edits));
        } catch (error) {
          if (error instanceof EditRefused) return refusal(`${error.message} The edits are for the script of draft ${from}.`);
          throw error;
        }
        editedTitle = edited.title;
      }

      if (script === null && file === null) {
        const found = ofSession.get(number);
        if (!found) return refusal(missingDraft(asked, [...ofSession.keys()]));
        if (!found.figure) return refusal(`Draft ${number} failed, there is no plot to show.`);
        const content = { title: title || found.title, script: found.script, figure: found.figure };
        // A chat is no thread that could hold a part: its caller draws the figure from the result
        const shown = { text: `Shown to the user as "${content.title}".` };
        if (role === CHAT_ROLE) return { ...shown, structured: content };
        await deps.publishUiPart({ session, role, tool: TOOL_NAME, at: new Date().toISOString(), content }, { isThreadRequired: true });
        return shown;
      }

      let source: string;
      if (script !== null && file === null) {
        source = script;
      } else if (file !== null && script === null) {
        const found = await workspaceFile(deps, session, file);
        if (!("path" in found)) return found;
        const { size } = await stat(found.path);
        if (size > MAX_FIGURE_BYTES) return tooLarge(size);
        source = await readFile(found.path, "utf8");
      } else {
        return refusal("Pass either `script` or `file`.");
      }

      let figure: Figure | undefined;
      if (script === null) {
        figure = parsedFigure(source);
        if (!figure) return refusal(`${file} holds no Plotly figure. Write it with fig.write_json.`);
      } else {
        try {
          figure = await deps.requestBackend<Figure>("POST", "/plots", { body: { script }, signal });
        } catch (error) {
          if (!(error instanceof BackendError && error.status === HTTP_UNPROCESSABLE)) throw error;
          return failedDraft(session, { title: title || editedTitle, script }, error.detail);
        }
      }
      const bytes = Buffer.byteLength(JSON.stringify(figure));
      const drafted = { title: title || editedTitle || figureTitle(figure), script };
      if (bytes > MAX_FIGURE_BYTES) return script === null ? tooLarge(bytes) : failedDraft(session, { ...drafted, script }, tooLargeText(bytes));
      let image: DraftImage;
      try {
        image = await drawImage(figure, signal);
      } catch (error) {
        if (!(error instanceof BackendError)) throw error;
        return script === null ? refusal(error.detail) : failedDraft(session, { ...drafted, script }, error.detail);
      }
      failures.delete(session);
      const drawn = rememberDraft(session, { ...drafted, figure, bytes });
      const answer = draftAnswer(drawn, image);
      const note = noteOn(figure, image);
      if (role === CHAT_ROLE) return { ...answer, structured: { draft: drawn, ...drafted, note } };
      return note ? { ...answer, text: `${answer.text}\n${note}` } : answer;
    },
  };
  return [tool];
};

const inMegabytes = (bytes: number): string => (bytes / 1024 / 1024).toFixed(1).replace(/\.0$/, "");

function tooLargeText(bytes: number): string {
  return `The figure has ${inMegabytes(bytes)} MB, at most ${inMegabytes(MAX_FIGURE_BYTES)} MB can be shown. Draw fewer points or slider steps.`;
}

function tooLarge(bytes: number): ToolResult {
  return refusal(tooLargeText(bytes));
}

function missingDraft(asked: unknown, numbers: number[]): string {
  if (asked === undefined) return "Pass `script` to draw a draft, or `draft` to show one.";
  const known = numbers.length > 0 ? `These are: ${numbers.join(", ")}.` : "None is.";
  return `Draft ${String(asked)} is not kept. ${known} Pass \`script\` to draw a new one.`;
}
