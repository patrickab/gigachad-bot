/**
 * `/files`: pick a file the current session branch changed through `edit` or `write`, then open it.
 * A terminal opens it in `$VISUAL`, `$EDITOR` or `nano`; other modes send the custom message `open-file` with its `path`.
 */
import { spawnSync } from "node:child_process";
import { statSync } from "node:fs";
import { homedir } from "node:os";
import { resolve } from "node:path";
import type { ExtensionAPI, ExtensionCommandContext, SessionEntry } from "@earendil-works/pi-coding-agent";

const OPEN_FILE_MESSAGE_TYPE = "open-file";

function isFile(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

/** Absolute paths of the existing files that successful `edit`/`write` calls changed, most recently changed first. */
function changedFiles(branch: readonly SessionEntry[], cwd: string): string[] {
  const callPaths = new Map<string, string>();
  const paths = new Set<string>();
  for (const entry of branch) {
    if (entry.type !== "message") continue;
    const message = entry.message;
    if (message.role === "assistant") {
      for (const part of message.content) {
        if (part.type === "toolCall" && (part.name === "edit" || part.name === "write") && typeof part.arguments.path === "string") callPaths.set(part.id, part.arguments.path);
      }
    } else if (message.role === "toolResult" && !message.isError) {
      const path = callPaths.get(message.toolCallId);
      if (!path) continue;
      const absolute = resolve(cwd, path);
      paths.delete(absolute);
      paths.add(absolute);
    }
  }
  return [...paths].filter(isFile).reverse();
}

function displayPath(path: string, cwd: string): string {
  const repo = resolve(cwd);
  const home = homedir();
  if (path.startsWith(`${repo}/`)) return `.${path.slice(repo.length)}`;
  if (path.startsWith(`${home}/`)) return `~${path.slice(home.length)}`;
  return path;
}

function editInTerminal(ctx: ExtensionCommandContext, path: string): Promise<number | null> {
  const editor = process.env.VISUAL || process.env.EDITOR || "nano";
  return ctx.ui.custom<number | null>((tui, _theme, _keybindings, done) => {
    tui.stop();
    // `$1` keeps a path with spaces whole while `editor` may carry its own arguments
    const result = spawnSync("sh", ["-c", `${editor} "$1"`, "files", path], { cwd: ctx.cwd, stdio: "inherit" });
    tui.start();
    tui.requestRender(true);
    done(result.status);
    return { render: () => [], invalidate: () => {} };
  });
}

export default function filesExtension(pi: ExtensionAPI): void {
  pi.registerCommand("files", {
    description: "Open a file this session branch changed",
    handler: async (_args, ctx) => {
      if (!ctx.hasUI) return;
      const files = changedFiles(ctx.sessionManager.getBranch(), ctx.cwd);
      if (files.length === 0) {
        ctx.ui.notify("No files changed in this session branch", "info");
        return;
      }
      const labels = files.map((path) => displayPath(path, ctx.cwd));
      const selected = await ctx.ui.select("Files changed in this session", labels);
      const path = selected === undefined ? undefined : files[labels.indexOf(selected)];
      if (!path) return;
      if (ctx.mode !== "tui") {
        // Stored in the session and read by the model like any custom message, so the text says what happened
        pi.sendMessage({ customType: OPEN_FILE_MESSAGE_TYPE, content: `The user opened ${path}`, display: true, details: { path } });
        return;
      }
      const exitCode = await editInTerminal(ctx, path);
      if (exitCode !== 0) ctx.ui.notify(`Editor exited with code ${exitCode}`, "error");
    },
  });
}
