// Native import on the t3 fork: one Pi session file becomes an idle `pi-bare` session continuing on a copy of it.
// - The given file is only read, never changed: the session continues on a copy in Pi's session store under the
//   server's home (`<home>/.pi/agent/sessions/<cwd directory>/<timestamp>_<uuid>.jsonl`), whose header holds a fresh
//   uuid as `id` and the original's resolved path as `importedFrom`; every other line is the original's. That uuid is
//   also the thread id, so a session's copy is found by its id
// - Idempotent per resolved path (symlinks and `..` resolved): the copies naming it in `importedFrom` are the imports
//   of it, and the first whose thread the fork still answers is the answer, without a new copy or applying `agent`.
//   The copies only say which thread ids belong to a path; whether a session exists is always asked of the fork.
//   A deleted thread answers `not_found` like one never created, so an import anew takes a fresh random uuid: the
//   fork would take a re-created thread id as a re-import of the deleted one
// - The thread is created by `thread.create` with `importedNativeThread` naming the copy; the fork's Pi driver resumes
//   it on the thread's first turn (spawning Pi with `--session <copy>`). Its `worktreePath` is the header's cwd: the
//   fork forks a file whose header names another cwd than the run's instead of continuing it
// - An `agent` is translated as createSession does, and PUT for the thread id before `thread.create`; without one
//   nothing is stored and the fork reads the empty definition, so the bare launch loads only the session
// - Rejections come before anything is copied or created: a harness without `importSessions` (before the file is
//   read), an `agent` the harness cannot honour, a file without a Pi session header (`invalid_input` naming the path),
//   a cwd that is no directory any more (`invalid_input` naming it). A failed PUT or `thread.create` removes the copy
// - Trap: two concurrent first imports of one path both create a session; nothing serialises them
// - The transcript holds no item for the file's earlier messages; Pi has them in its context
// - Lines after the header that are no JSON (a session cut off mid-write) are skipped when the title is derived
// - Declares `importSessions` for `pi-bare` alone (`UNPROVEN_CAPABILITIES_BY_HARNESS`)
// Works with `engine.ts` (delegates here, hands in its project lookup, definitions and per-harness capabilities),
// `agentDefinition.ts`, `mapping.ts` (session summaries) and `errors.ts`.
import { createReadStream } from "node:fs";
import { mkdir, readdir, readFile, realpath, rm, stat, writeFile } from "node:fs/promises";
import { isAbsolute, join } from "node:path";
import { createInterface } from "node:readline";

import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type HarnessId,
  type SessionSummary,
} from "harness-bridge";

import { translateDefinition, type ThreadDefinitions } from "./agentDefinition";
import { translatingWireErrors, unsupported } from "./errors";
import { toSessionSummary } from "./mapping";
import type { HarnessCapabilities, UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";
import type { T3Project, T3ThreadProjection } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["importSessions"]);
/** Only Pi session files are imported. */
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {
  "claude-bare": ["importSessions"],
  "codex-bare": ["importSessions"],
};

/** The fork's model selection for the pi driver that keeps the model Pi resumes the session with. */
const RESUMED_MODEL = "default";
const TITLE_MAX_LENGTH = 100;
const FALLBACK_TITLE = "Imported session";
const COMMAND_ORIGIN = { createdBy: "user", creationSource: "server" } as const;
const SESSION_FILE_EXTENSION = ".jsonl";

/** The first line of a Pi session file, as far as the import reads and writes it. */
type PiSessionHeader = { type: "session"; id: string; cwd: string; importedFrom?: string };
type PiUserContent = string | { type: string; text?: string }[];
type PiEntry =
  | { type: "message"; message: { role: string; content: PiUserContent } }
  | { type: "session_info"; name?: string };
type PiSession = { path: string; content: string; header: PiSessionHeader; entries: PiEntry[] };

type ImportInput = { harness: HarnessId; path: string; agent?: AgentDefinition };
/** What the engine hands the import: its project lookup, its definitions and its per-harness capabilities. */
export type ImportContext = {
  capabilitiesOf: HarnessCapabilities;
  definitions: ThreadDefinitions;
  projectFor: (workspace: string) => Promise<T3Project>;
};

export async function importNative(wire: Wire, input: ImportInput, context: ImportContext): Promise<SessionSummary> {
  if (!context.capabilitiesOf(input.harness).has("importSessions")) throw unsupported("importSessions");
  const definition = input.agent === undefined ? undefined : await translateDefinition(input.harness, input.agent);
  const original = await readPiSession(input.path);
  const sessionsDirectory = await piSessionsDirectory(wire, original.header.cwd);
  const earlierImport = await existingImportOf(wire, sessionsDirectory, original.path);
  if (earlierImport !== undefined) return earlierImport;

  await ensureDirectoryExists(original.header.cwd);
  const project = await context.projectFor(original.header.cwd);
  const threadId = crypto.randomUUID();
  const copyPath = join(sessionsDirectory, `${piFileTimestamp(new Date())}_${threadId}${SESSION_FILE_EXTENSION}`);
  await mkdir(sessionsDirectory, { recursive: true });
  await writeFile(copyPath, copyContent(original, threadId), { flag: "wx" });
  try {
    if (definition !== undefined) await context.definitions.put(threadId, definition);
    await translatingWireErrors(
      wire.call("orchestration.dispatchCommand", {
        type: "thread.create",
        ...COMMAND_ORIGIN,
        commandId: crypto.randomUUID(),
        threadId,
        projectId: project.id,
        title: titleOf(original.entries),
        modelSelection: { instanceId: input.harness, model: RESUMED_MODEL },
        runtimeMode: "full-access",
        interactionMode: "default",
        branch: null,
        worktreePath: original.header.cwd,
        importedNativeThread: { ref: { driver: "pi", nativeId: copyPath, strength: "strong" } },
      }),
    );
  } catch (error) {
    await rm(copyPath, { force: true });
    throw error;
  }
  const session = await existingSession(wire, threadId);
  if (session === undefined) throw new EngineError("unavailable", `The fork does not answer the created thread ${threadId}`);
  return session;
}

/** The file at its resolved path with its header and later entries; rejects `invalid_input` naming `path` otherwise. */
async function readPiSession(path: string): Promise<PiSession> {
  const notASession = (reason: string) =>
    new EngineError("invalid_input", `${path} is no readable Pi session file: ${reason}`);
  if (!isAbsolute(path)) throw notASession("the path is not absolute");
  const readOriginal = async () => {
    const resolvedPath = await realpath(path);
    return { resolvedPath, content: await readFile(resolvedPath, "utf8") };
  };
  const { resolvedPath, content } = await readOriginal().catch((error: Error) => {
    throw notASession(error.message);
  });
  const [headerLine = "", ...entryLines] = content.split("\n");
  const header = parseJsonLine(headerLine);
  if (!isPiSessionHeader(header)) throw notASession("its first line is no session header with an absolute cwd");
  const entries = entryLines.map(parseJsonLine).filter((entry): entry is PiEntry => entry !== undefined);
  return { path: resolvedPath, content, header, entries };
}

function isPiSessionHeader(value: unknown): value is PiSessionHeader {
  if (typeof value !== "object" || value === null) return false;
  const header = value as Partial<PiSessionHeader>;
  return header.type === "session" && typeof header.cwd === "string" && isAbsolute(header.cwd);
}

function parseJsonLine(line: string): unknown {
  try {
    return JSON.parse(line);
  } catch {
    return undefined;
  }
}

/** The session of the newest copy of `originalPath` whose thread the fork still answers. */
async function existingImportOf(
  wire: Wire,
  sessionsDirectory: string,
  originalPath: string,
): Promise<SessionSummary | undefined> {
  const fileNames = await readdir(sessionsDirectory).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });
  const newestFirst = fileNames.filter((name) => name.endsWith(SESSION_FILE_EXTENSION)).sort().reverse();
  for (const fileName of newestFirst) {
    const header = parseJsonLine(await firstLineOf(join(sessionsDirectory, fileName)));
    const isCopyOfOriginal = isPiSessionHeader(header) && header.importedFrom === originalPath;
    if (!isCopyOfOriginal) continue;
    const session = await existingSession(wire, header.id);
    if (session !== undefined) return session;
  }
  return undefined;
}

async function firstLineOf(path: string): Promise<string> {
  const lines = createInterface({ input: createReadStream(path, { encoding: "utf8" }), crlfDelay: Infinity });
  try {
    for await (const line of lines) return line;
    return "";
  } finally {
    lines.close();
  }
}

/** The thread's session, or `undefined` when the fork answers it as unknown (also after its deletion). */
async function existingSession(wire: Wire, threadId: string): Promise<SessionSummary | undefined> {
  const projection = await translatingWireErrors(
    wire.call<T3ThreadProjection>("orchestration.getThreadProjection", { threadId, fields: ["runs"] }),
  ).catch((error: unknown) => {
    if (error instanceof EngineError && error.code === "not_found") return undefined;
    throw error;
  });
  return projection === undefined ? undefined : toSessionSummary(projection);
}

async function ensureDirectoryExists(cwd: string): Promise<void> {
  const isDirectory = await stat(cwd).then(
    (status) => status.isDirectory(),
    () => false,
  );
  if (!isDirectory) {
    throw new EngineError("invalid_input", `The session's working directory ${cwd} no longer exists`);
  }
}

/** Pi's session directory for `cwd` under the server's home. */
async function piSessionsDirectory(wire: Wire, cwd: string): Promise<string> {
  const config = await translatingWireErrors(wire.call<{ homeDirectory?: string }>("server.getConfig", {}));
  if (config.homeDirectory === undefined) {
    throw new EngineError("unavailable", "The fork's server config names no home directory");
  }
  return join(config.homeDirectory, ".pi", "agent", "sessions", piCwdDirectoryName(cwd));
}

/** Pi's directory name for a cwd: `/home/noob/git` -> `--home-noob-git--`. */
function piCwdDirectoryName(cwd: string): string {
  return `--${cwd.replace(/^\//, "").replaceAll("/", "-")}--`;
}

/** Pi's file name timestamp: the ISO time with `:` and `.` as `-`. */
function piFileTimestamp(time: Date): string {
  return time.toISOString().replace(/[:.]/g, "-");
}

/** The original's text with a header of the copy's own (`id`, `importedFrom`); every other line unchanged. */
function copyContent(original: PiSession, id: string): string {
  const headerEnd = original.content.indexOf("\n");
  const rest = headerEnd === -1 ? "" : original.content.slice(headerEnd);
  const header: PiSessionHeader = { ...original.header, id, importedFrom: original.path };
  return JSON.stringify(header) + rest;
}

/** The last `session_info` name, else the first line of the first user message, else a fixed title. */
function titleOf(entries: PiEntry[]): string {
  const sessionName = entries
    .flatMap((entry) => (entry.type === "session_info" && entry.name?.trim() ? [entry.name.trim()] : []))
    .at(-1);
  if (sessionName !== undefined) return sessionName;
  const firstUserMessage = entries.find((entry) => entry.type === "message" && entry.message.role === "user");
  const firstUserText = firstUserMessage?.type === "message" ? textOf(firstUserMessage.message.content) : "";
  const firstLine = (firstUserText.trim().split("\n")[0] ?? "").slice(0, TITLE_MAX_LENGTH).trim();
  return firstLine === "" ? FALLBACK_TITLE : firstLine;
}

function textOf(content: PiUserContent): string {
  if (typeof content === "string") return content;
  return content.map((part) => (part.type === "text" ? (part.text ?? "") : "")).join("");
}
