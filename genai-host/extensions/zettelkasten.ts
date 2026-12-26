/**
 * Pi extension of the threads with the zettelkasten tools (`src/tools/zettelkasten.ts`), whose search answers paths as
 * `$ZK_ROOT/<folder>/<note>.md`:
 *
 * - Pi's file tools expand no variables: a path starting with `$ZK_ROOT` gets the real folder before the tool runs
 * - A note the agent edited or wrote with a file tool becomes `unread: true`, so the user sees that it changed. Changes made
 *   through bash are not seen
 *
 * - Consumes: `ZK_ROOT`, by default `~/zettelkasten` as in `src/zettelkasten/store.ts`, and sets it for the agent's shell
 * - Runs in Pi's Node process, so it cannot import the store, which needs Bun. It changes the header by line and leaves a
 *   header it does not understand alone
 */
import { readFile, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { isAbsolute, join, relative, resolve } from "node:path";
import { type ExtensionAPI, withFileMutationQueue } from "@earendil-works/pi-coding-agent";

const FILE_TOOLS: ReadonlySet<string> = new Set(["read", "edit", "write", "grep", "find", "ls"]);
const CHANGING_TOOLS: ReadonlySet<string> = new Set(["edit", "write"]);
const ROOT_VARIABLE = /^\$(?:ZK_ROOT|\{ZK_ROOT\})(?=\/|$)/;
const HEADER = /^---(\r?\n)([\s\S]*?)\r?\n---(?=\r?\n|$)/;
const HEADER_ENTRY = /^[\p{L}\p{N}_-]+:(?:\s|$)/mu;
const UNREAD_ENTRY = /^unread:.*$/m;

export default function (pi: ExtensionAPI) {
  // "ZK" is short for zettelkasten.
  const root = resolve((process.env.ZK_ROOT ||= join(homedir(), "zettelkasten")));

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
        const marked = markedUnread(source);
        if (marked !== source) await writeFile(path, marked);
      });
    } catch (error) {
      // The edit itself is done: only the mark is missing.
      console.error(`marking ${path} as unread failed:`, error);
    }
  });
}

const isNote = (path: string): boolean => path.endsWith(".md") && !isAbsolute(path) && !path.split("/").some((part) => part.startsWith("."));

function markedUnread(source: string): string {
  const header = HEADER.exec(source);
  if (!header) return source.startsWith("---") ? source : `---\nunread: true\n---\n\n${source}`;
  const [head, lineEnd, entries] = header as unknown as [string, string, string];
  if (!HEADER_ENTRY.test(entries)) return source;
  const marked = UNREAD_ENTRY.test(entries)
    ? entries.replace(UNREAD_ENTRY, (line) => `unread: true${line.endsWith("\r") ? "\r" : ""}`)
    : `${entries}${lineEnd}unread: true`;
  return `---${lineEnd}${marked}${lineEnd}---${source.slice(head.length)}`;
}
