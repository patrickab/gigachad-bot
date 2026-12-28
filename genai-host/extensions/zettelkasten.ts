/**
 * Pi extension for threads that work on the user's zettelkasten with file tools: a path may start with `$ZK_ROOT`, and a
 * note changed by `edit` or `write` is marked as unread. Changes made through bash are not marked.
 */
import { readFile, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { isAbsolute, relative, resolve } from "node:path";
import { type ExtensionAPI, withFileMutationQueue } from "@earendil-works/pi-coding-agent";
import { withUnreadMark, zettelkastenDir } from "../src/zettelkasten/noteFile.ts";

const FILE_TOOLS: ReadonlySet<string> = new Set(["read", "edit", "write", "grep", "find", "ls"]);
const CHANGING_TOOLS: ReadonlySet<string> = new Set(["edit", "write"]);
const ROOT_VARIABLE = /^\$(?:ZK_ROOT|\{ZK_ROOT\})(?=\/|$)/;

export default function (pi: ExtensionAPI) {
  // The agent's shell inherits it.
  process.env.ZK_ROOT = zettelkastenDir();
  const root = resolve(process.env.ZK_ROOT);

  pi.on("tool_call", (event) => {
    const input = event.input as { path?: unknown };
    if (!FILE_TOOLS.has(event.toolName) || typeof input.path !== "string") return;
    input.path = input.path.replace(ROOT_VARIABLE, () => root);
  });

  pi.on("tool_result", async (event, ctx) => {
    if (event.isError || !CHANGING_TOOLS.has(event.toolName) || typeof event.input.path !== "string") return;
    const path = resolve(ctx.cwd, event.input.path.replace(ROOT_VARIABLE, () => root).replace(/^~(?=\/)/, () => homedir()));
    if (!isNote(relative(root, path))) return;
    try {
      await withFileMutationQueue(path, async () => {
        const source = await readFile(path, "utf8");
        const marked = withUnreadMark(source);
        if (marked !== source) await writeFile(path, marked);
      });
    } catch (error) {
      // The edit itself is done: only the mark is missing.
      console.error(`marking ${path} as unread failed:`, error);
    }
  });
}

const isNote = (path: string): boolean => path.endsWith(".md") && !isAbsolute(path) && !path.split("/").some((part) => part.startsWith("."));
