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
// - Declares `importSessions` and `resyncSessions` for `pi-bare` alone (`UNPROVEN_CAPABILITIES_BY_HARNESS`)
// Resync (`resyncNative`): hands the entries the original gained since to the fork's native-entries route.
// - An entry is a line after the header that parses as a JSON object with a string `id`; a cut-off line is none
// - Writes no file: the fork appends the lines byte for byte to the copy (after releasing an idle Pi process) and
//   adds a run-less transcript item per user / assistant message, all under the thread's lock
// - Refusals come first, in this order: capability / unknown session, a running turn, no copy with `importedFrom`
//   or an unreadable original, the copy's entry ids no prefix of the original's (`diverged`). Nothing new answers 0
//   without calling the fork. The fork's own refusals (a turn between the read and the call) are mapped, not retried
// - Trap: a copy without any entry cannot be resynced: the fork's guard needs the id of the copy's last entry
// Works with `engine.ts` (delegates here, hands in its project lookup, definitions and per-harness capabilities),
// `agentDefinition.ts`, `mapping.ts` (session summaries), `errors.ts` and the fork's native-entries HTTP route.
import { createReadStream } from "node:fs";
import { mkdir, readdir, readFile, realpath, rm, stat, writeFile } from "node:fs/promises";
import { isAbsolute, join } from "node:path";
import { createInterface } from "node:readline";

import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type ConflictReason,
  type HarnessId,
  type ResyncResult,
  type SessionId,
  type SessionSummary,
} from "harness-bridge";

import { translateDefinition, type ThreadDefinitions } from "./agentDefinition";
import { translatingWireErrors, unsupported } from "./errors";
import { toSessionSummary } from "./mapping";
import type { HarnessCapabilities, UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";
import type { T3Project, T3ThreadProjection } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["importSessions", "resyncSessions"]);
/** Only Pi session files are imported. */
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {
  "claude-bare": ["importSessions", "resyncSessions"],
  "codex-bare": ["importSessions", "resyncSessions"],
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
/** One entry line of a session file as read, with the native entry id resync matches entries by. */
type NativeEntry = { id: string; line: string };
type PiSession = {
  path: string;
  content: string;
  header: PiSessionHeader;
  entries: PiEntry[];
  nativeEntries: NativeEntry[];
};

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

export async function resyncNative(
  wire: Wire,
  id: SessionId,
  capabilitiesOf: HarnessCapabilities,
): Promise<ResyncResult> {
  const projection = await translatingWireErrors(
    wire.call<T3ThreadProjection>("orchestration.getThreadProjection", { threadId: id, fields: ["runs"] }),
  );
  const session = toSessionSummary(projection);
  if (!capabilitiesOf(session.harness).has("resyncSessions")) throw unsupported("resyncSessions");
  if (session.status === "running") throw conflict("running", `Session ${id} is running a turn`);

  const copy = await importedCopyOf(wire, session);
  const original = await readPiSession(copy.importedFrom);
  const copyIds = copy.session.nativeEntries.map((entry) => entry.id);
  const isCopyPrefixOfOriginal = copyIds.every((entryId, index) => original.nativeEntries[index]?.id === entryId);
  if (!isCopyPrefixOfOriginal) {
    throw conflict("diverged", `Session ${id} holds entries its original ${original.path} lacks`);
  }
  const newEntries = original.nativeEntries.slice(copyIds.length);
  if (newEntries.length === 0) return { appendedEntries: 0 };

  const expectedLastEntryId = copyIds.at(-1);
  if (expectedLastEntryId === undefined) {
    throw new EngineError("invalid_input", `Session ${id} holds no entry the original's new entries can follow`);
  }
  const lines = newEntries.map((entry) => entry.line);
  await appendNativeEntries(wire, id, { expectedLastEntryId, lines });
  return { appendedEntries: lines.length };
}

/** The session's copy in Pi's session store (named by its id) and the original its header names. */
async function importedCopyOf(
  wire: Wire,
  session: SessionSummary,
): Promise<{ session: PiSession; importedFrom: string }> {
  const notImported = new EngineError("invalid_input", `Session ${session.id} was not made by importNative`);
  const sessionsDirectory = await piSessionsDirectory(wire, session.workspace);
  const fileNames = await readdir(sessionsDirectory).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });
  const copyName = fileNames.find((name) => name.endsWith(`_${session.id}${SESSION_FILE_EXTENSION}`));
  if (copyName === undefined) throw notImported;
  const copy = await readPiSession(join(sessionsDirectory, copyName));
  if (copy.header.importedFrom === undefined) throw notImported;
  return { session: copy, importedFrom: copy.header.importedFrom };
}

const NATIVE_ENTRIES_REFUSALS: Record<string, (id: SessionId) => EngineError> = {
  thread_not_found: (id) => new EngineError("not_found", `Unknown session ${id}`),
  not_native_pi_import: (id) => new EngineError("invalid_input", `Session ${id} is no imported Pi session`),
  native_session_missing: (id) => new EngineError("invalid_input", `The Pi session file of session ${id} is gone`),
  thread_busy: (id) => conflict("running", `Session ${id} is running a turn`),
  native_session_diverged: (id) => conflict("diverged", `Session ${id} gained entries during the resync`),
};

/** POSTs `body` to the fork's native-entries route; a refusal rejects as its `EngineError`. */
async function appendNativeEntries(
  wire: Wire,
  id: SessionId,
  body: { expectedLastEntryId: string; lines: string[] },
): Promise<void> {
  const response = await translatingWireErrors(
    wire.http(`/api/gigachad/threads/${encodeURIComponent(id)}/native-entries`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }),
  );
  if (response.ok) return;
  const errorTag = await response.json().then(
    (refusal: { error?: unknown }) => String(refusal.error),
    () => "no JSON body",
  );
  const refusal = NATIVE_ENTRIES_REFUSALS[errorTag]?.(id);
  throw refusal ?? new EngineError("unavailable", `The fork's native-entries route answered ${response.status} ${errorTag}`);
}

function conflict(reason: ConflictReason, message: string): EngineError {
  return new EngineError("conflict", message, undefined, undefined, reason);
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
  return { path: resolvedPath, content, header, entries, nativeEntries: entryLines.flatMap(nativeEntryOf) };
}

function nativeEntryOf(line: string): NativeEntry[] {
  const parsed = parseJsonLine(line);
  const hasStringId = typeof parsed === "object" && parsed !== null && typeof (parsed as { id?: unknown }).id === "string";
  return hasStringId ? [{ id: (parsed as { id: string }).id, line }] : [];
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
