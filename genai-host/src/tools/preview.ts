// The `show_preview` tool: shows the user a file of the thread's working directory in a tab that follows it on disk.
import { realpath, stat } from "node:fs/promises";
import { relative, resolve, sep } from "node:path";
import type { Tool, ToolResult } from "harness-bridge/tools";
import type { SessionId } from "harness-bridge";
import type { ToolDeps, ToolFactory } from "./deps.ts";

const TOOL_NAME = "show_preview";
const MAX_TITLE_LENGTH = 80;

const refusal = (text: string): ToolResult => ({ text, isError: true });

/** The real path of `file`, or a refusal when it is no file inside the working directory once symlinks are resolved. */
export async function workspaceFile(deps: ToolDeps, session: SessionId, file: string): Promise<{ path: string } | ToolResult> {
  const workspace = await deps.sessionWorkspace(session);
  if (workspace === undefined) return refusal("This session has no working directory to show files from.");
  const folder = await realpath(workspace);
  const path = await realpath(resolve(folder, file)).catch(() => undefined);
  if (path === undefined) return refusal(`There is no file ${file}.`);
  if (!isInside(path, folder)) return refusal(`${file} is outside the working directory.`);
  if (!(await stat(path)).isFile()) return refusal(`${file} is no file.`);
  return { path };
}

function isInside(path: string, folder: string): boolean {
  const inner = relative(folder, path);
  return inner !== "" && inner !== ".." && !inner.startsWith(`..${sep}`);
}

export const previewTools: ToolFactory = (deps) => {
  const tool: Tool = {
    name: TOOL_NAME,
    description:
      "Show the user a file of your working directory beside the chat: an image, PDF, HTML page, Markdown or text file you " +
      "made or changed. The open tab follows the file, so do not call again after an edit. An HTML page must be " +
      "self-contained (https resources load, relative ones and fetch do not). Use `show_widget` for a page that belongs in no file.",
    inputSchema: {
      type: "object",
      properties: {
        title: { type: "string", description: "Short name shown on the tab and in the chat" },
        file: { type: "string", description: "Path, relative to the working directory or absolute inside it" },
      },
      required: ["title", "file"],
      additionalProperties: false,
    },
    async call(input, { session, role }): Promise<ToolResult> {
      const title = typeof input.title === "string" ? input.title.trim().slice(0, MAX_TITLE_LENGTH) : "";
      if (!title || typeof input.file !== "string" || !input.file) return refusal("Pass a non-empty `title` and `file`.");
      const file = await workspaceFile(deps, session, input.file);
      if (!("path" in file)) return file;
      await deps.publishUiPart({ session, role, tool: TOOL_NAME, at: new Date().toISOString(), content: { title, file: file.path } });
      return { text: `Shown to the user as "${title}".` };
    },
  };
  return [tool];
};
