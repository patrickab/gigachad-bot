/**
 * The map tools of every agent over the `repo-map` package: `map_read` and `map_write`.
 * - `map_read`: without a path the repository index (`files: true` adds each directory's files); a list of `directories`
 *   or of `files` answers their views at the context's commit (default detail: full for one path, reduced for several);
 *   one directory with `files` true or false answers the index of its subtree, with or without files;
 *   a test file or test directory has a view of its own, also for one directory with `files`; an unknown path is
 *   answered as unknown in its entry and fails nothing else; a long answer comes in parts (`diff-pages.ts`)
 * - `detail: "usage"`, for a list of `files` only: who uses each export and which tests load the file, at the commit
 * - A supervisor session gets `map_read` only (`SUPERVISOR_MAP_READ`): its cwd's checkout at HEAD
 * - `map_write`: a structured overview (or its confirm), a file note, a batch of notes or a confirm of notes; notes are
 *   checked against the working tree of `cwd`
 * - A batch checks its notes against one read of the working tree: a refused entry never blocks the others, a failed
 *   read refuses them all
 * - The store, the commit and the author come from the caller's context, never from the model; the rules are the package's
 *   (`NOTE_READER_GUIDANCE`, `NOTE_WRITER_GUIDANCE`, `OVERVIEW_WRITER_GUIDANCE` embedded unchanged)
 * - Map-use log (`map-use.ts`): one `read` line per directory or file found, with the level shown (`usage` included), one
 *   for an index with files, none for an index of directories alone; and a line per write, also a refused one
 * - A task's context (`taskMapContext`) reads and checks at a snapshot of its worktree: a coder never commits, and an
 *   overview written against the snapshot is current once the same content merges
 * - A scout's accepted writes (`scoutDir` in the context) are appended to its written log
 * - With `writes` in the context `map_write` refuses every other directory's overview; notes are not limited by it
 * - `MAP_TOOL_SPECS`: the tools the agent tool table (`agent-tools.ts`) serves; `pi/map-tools.ts` registers them in Pi
 */
import { arr, bool, int, obj, oneOf, opt, str, union, type Schema, type Static } from "harness-bridge/schema";
import {
  confirmNotes,
  confirmOverview,
  NOTE_READER_GUIDANCE,
  NOTE_WRITER_GUIDANCE,
  OVERVIEW_WRITER_GUIDANCE,
  readMapViews,
  readFileUsages,
  readRepositoryIndex,
  renderFileUsages,
  renderMapViews,
  renderOverview,
  renderRepositoryIndex,
  subtreeIndexOf,
  headCommit,
  repoStoreName,
  writeNote,
  writeNotes,
  writeOverview,
  type Author,
  type MapDetail,
  type MapViewEntry,
  type MapViewRequest,
  type WriteResult,
} from "memory-store/repo-map";
import { mapTextState, recordMapUse, type MapUse, type MapUser, type MapUseTarget, type NoteOutcome } from "../agents/map-use.ts";
import type { AgentRole } from "../agents/agent-roles.ts";
import { directoryPath, writtenLog } from "../agents/scouts.ts";
import { snapshotCommit } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { textPage } from "../task/diff-pages.ts";
import type { TaskRecord } from "../task/tasks.ts";
import { toolError, toolText } from "./factory-call.ts";

export const MAP_TOOLS = ["map_read", "map_write"] as const;
export type MapToolName = (typeof MAP_TOOLS)[number];

/** Who calls the map tools: its role, the author its writes name, its plan (null: none) and pi session. */
export type MapAgent = { role: AgentRole; author: Author; plan: string | null; session: string };

/** The map's store, a checkout of its repository and the commit pages are read at and writes checked against. */
export type MapLocation = { store: string; cwd: string; commit: string };

/** `writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded. */
export type MapToolContext = MapAgent & MapLocation & { writes?: readonly string[]; scoutDir?: string };

export async function mapLocation(cwd: string, commit: string): Promise<MapLocation> {
  return { store: await repoStoreName(cwd), cwd, commit };
}

/** The map context of the repository `cwd` is a checkout of, at `commit`. */
export async function mapToolContext(cwd: string, commit: string, agent: MapAgent): Promise<MapToolContext> {
  return { ...(await mapLocation(cwd, commit)), ...agent };
}

/** The map context of a task's coder, whose pi session `session` works in the worktree `cwd`. */
export async function taskMapContext({ id, role = "coder", plan }: TaskRecord, cwd: string, session: string): Promise<MapToolContext> {
  const commit = await snapshotCommit(runCommand, cwd, `chore: the working tree of task ${id}`);
  return mapToolContext(cwd, commit, { role, author: { role, id }, plan, session });
}

const directoryName = (directory: string) => (directory === "" ? "the root" : directory);

type MapToolResult = ReturnType<typeof toolText> & { isError?: boolean };
type MapToolDefinition<Params> = { label: string; description: string; promptSnippet: string; parameters: Schema<Params> };
export type MapTool<Params, Context> = MapToolDefinition<Params> & { run: (params: Params, context: Context) => Promise<MapToolResult> };
const DIRECTORY_HINT = 'repository-relative, e.g. "src/pi"; "" is the root';
const FILE_HINT = 'repository-relative, e.g. "src/pi/index.ts"';
const lines = (description: string) => arr(str(), { description: `${description}, one line each` });
/** The most notes one `map_write` batch takes. */
const MAX_BATCH_NOTES = 150;

const MAP_DETAILS = ["short", "reduced", "full"] as const satisfies readonly MapDetail[];
/** `usage` is a detail of the tool alone, never a default. */
const READ_DETAILS = [...MAP_DETAILS, "usage"] as const;
const READ_PARAMS = obj({
  directories: opt(arr(str(), { description: `Directories (${DIRECTORY_HINT}): their views`, minItems: 1 })),
  files: opt(
    union([arr(str(), { minItems: 1 }), bool()], {
      description: `A list of files (${FILE_HINT}): their views, a file's full view holds the content hash a note write passes back; \`true\` without \`directories\`: the index with each directory's files; \`true\` or \`false\` with one directory: the index of everything below it, with or without files`,
    }),
  ),
  detail: opt(oneOf(READ_DETAILS, { description: "Views: short (one line, for a directory also one per own file), reduced (all written text) or full (also imports and interfaces); default full for one path, reduced for several" })),
  part: opt(int({ minimum: 1, description: "Which part of a long answer; default 1" })),
});
type ReadParams = Static<typeof READ_PARAMS>;
const NOTE_REQUIRED_FIELDS = {
  file: str({ description: `Note: the file (${FILE_HINT})` }),
  contentHash: str({ description: "Note: the content hash map_read gave for the file" }),
  summary: str({ description: "Note and overview: one line" }),
  description: str({ description: "Note: what the file does and why it exists; overview: what the directory is for and how its parts connect" }),
  consumes: lines("Note: what the file takes"),
  provides: lines("Note: what the file offers"),
};
const NOTE_OPTIONAL_FIELDS = {
  invariants: opt(lines("Note: what must hold")),
  state: opt(lines("Note: the state it keeps")),
  facts: opt(lines("Note: free facts")),
  entry: opt(str({ description: "Note: one line, what a reader enters the system through here; omit when nothing" })),
};
const NOTE_PARAMS = obj({ ...NOTE_REQUIRED_FIELDS, ...NOTE_OPTIONAL_FIELDS });
const WRITE_PARAMS = obj({
  directory: opt(str({ description: `Overview: the directory (${DIRECTORY_HINT})` })),
  base: opt(str({ description: "Overview: the version you read; omit when it had none" })),
  boundaries: opt(lines("Overview: what the directory must not depend on and who may depend on it")),
  whereToChange: opt(
    arr(obj({ change: str(), paths: arr(str(), { minItems: 1 }) }), {
      description: "Overview: rows {change, paths}, a kind of change and the files or directories inside the directory to start at",
    }),
  ),
  file: opt(NOTE_REQUIRED_FIELDS.file),
  contentHash: opt(NOTE_REQUIRED_FIELDS.contentHash),
  summary: opt(NOTE_REQUIRED_FIELDS.summary),
  description: opt(NOTE_REQUIRED_FIELDS.description),
  consumes: opt(NOTE_REQUIRED_FIELDS.consumes),
  provides: opt(NOTE_REQUIRED_FIELDS.provides),
  ...NOTE_OPTIONAL_FIELDS,
  notes: opt(
    arr(NOTE_PARAMS, { description: `Notes: 1 to ${MAX_BATCH_NOTES} notes, each with a single note's fields`, minItems: 1, maxItems: MAX_BATCH_NOTES }),
  ),
  confirm: opt(lines("Confirm: the files whose notes still hold")),
});
type WriteParams = Static<typeof WRITE_PARAMS>;
type WriteField = keyof WriteParams;
type OverviewParams = { directory: string } & Pick<WriteParams, "base" | "summary" | "description" | "boundaries" | "whereToChange">;
type NoteParams = Static<typeof NOTE_PARAMS>;

/** The fields each mode of `map_write` requires and allows; a call names exactly one mode's. */
const WRITE_MODES = {
  overview: { required: ["directory", "summary"], optional: ["base", "description", "boundaries", "whereToChange"] },
  overviewConfirm: { required: ["directory"], optional: ["base"] },
  note: { required: ["file", "contentHash", "summary", "description", "consumes", "provides"], optional: ["invariants", "state", "facts", "entry"] },
  notes: { required: ["notes"], optional: [] },
  confirm: { required: ["confirm"], optional: [] },
} satisfies Record<string, { required: WriteField[]; optional: WriteField[] }>;
type WriteMode = keyof typeof WRITE_MODES;

function writeModeOf(params: WriteParams): WriteMode | undefined {
  const given = (Object.keys(params) as WriteField[]).filter((field) => params[field] !== undefined);
  const isModeOf = ({ required, optional }: { required: WriteField[]; optional: WriteField[] }) =>
    required.every((field) => given.includes(field)) && given.every((field) => required.includes(field) || optional.includes(field));
  return (Object.keys(WRITE_MODES) as WriteMode[]).find((mode) => isModeOf(WRITE_MODES[mode]));
}

/** The directories and files among `entries`, shown at `level`; a test path has no state, as the map keeps no text of it. */
function shownTargets(entries: readonly MapViewEntry[], level: MapDetail): MapUseTarget[] {
  return entries.flatMap((entry): MapUseTarget[] => {
    const { path } = entry;
    switch (entry.kind) {
      case "directory": return [{ target: "directory", path, level, state: mapTextState(entry.state) }];
      case "file": return [{ target: "file", path, level, state: mapTextState(entry.status.state) }];
      case "test-directory": return [{ target: "directory", path, level, state: null }];
      case "test-file": return [{ target: "file", path, level, state: null }];
      case "unknown": return [];
    }
  });
}

/** `map_read` at `location`, logged for `reader` in the log of `plan`. */
async function readMap(params: ReadParams, location: MapLocation, reader: MapUser, plan: string | null): Promise<MapToolResult> {
  const { store, cwd, commit } = location;
  const { directories, files, detail, part = 1 } = params;
  const answer = async (text: string, shown: readonly MapUseTarget[]): Promise<MapToolResult> => {
    const page = textPage(text, part);
    // Further parts belong to the read the first part logged
    if (part === 1) await recordMapUse(plan, shown.map((target) => ({ kind: "read", ...reader, ...target })));
    return toolText(page);
  };
  const fileList = Array.isArray(files) ? files : undefined;
  if (directories !== undefined && fileList !== undefined) return toolError("map_read: give `directories` or `files`, not both");
  if (detail === "usage") {
    if (fileList === undefined) return toolError("map_read: `detail` usage needs a list of `files`, only a file has exports with users");
    const usages = await readFileUsages(cwd, fileList, { store, commit });
    const shown = [...usages.keys()].map((path): MapUseTarget => ({ target: "file", path, level: "usage", state: null }));
    return answer(renderFileUsages(fileList, usages), shown);
  }
  const isIndexRead = fileList === undefined && (directories === undefined || files !== undefined);
  if (isIndexRead) {
    if (detail !== undefined) return toolError("map_read: `detail` needs `directories` or a list of `files`, the index has none");
    if (directories !== undefined && directories.length > 1) return toolError("map_read: `files` true or false takes one directory");
    const index = await readRepositoryIndex(cwd, { store, commit, files: files === true });
    const directory = directoryPath(directories?.[0] ?? "");
    const subtree = subtreeIndexOf(index, directory);
    if (!("kind" in subtree)) {
      const start = subtree.directories.find(({ path }) => path === directory);
      const shown: MapUseTarget = { target: "directory", path: directory, level: "short", state: mapTextState(start?.state ?? "unexplored") };
      return answer(renderRepositoryIndex(subtree), files === true ? [shown] : []);
    }
    // A directory the index lacks may hold tests, which have a view of their own
    const testDetail = files ? "full" : "reduced";
    const entries = await readMapViews(cwd, [{ kind: "directory", path: directory, detail: testDetail }], { store, commit });
    return answer(renderMapViews(entries), shownTargets(entries, testDetail));
  }
  const paths = directories?.map(directoryPath) ?? fileList!;
  const viewDetail = detail ?? (paths.length === 1 ? "full" : "reduced");
  const kind = directories !== undefined ? "directory" : "file";
  const requests = paths.map((path): MapViewRequest => ({ kind, path, detail: viewDetail }));
  const entries = await readMapViews(cwd, requests, { store, commit });
  return answer(renderMapViews(entries), shownTargets(entries, viewDetail));
}

async function writeMap(params: WriteParams, context: MapToolContext): Promise<MapToolResult> {
  const mode = writeModeOf(params);
  if (mode === "overview" || mode === "overviewConfirm") return writeDirectoryOverview(params as OverviewParams, context);
  if (mode === "note") return writeFileNote(params as NoteParams, context);
  if (mode === "notes") return writeFileNotes(params.notes!, context);
  if (mode === "confirm") return confirmFileNotes(params.confirm!, context);
  return toolError("map_write: give exactly one mode's fields: overview {directory, base?, summary, description?, boundaries?, whereToChange?}, its confirm {directory, base?}, note {file, contentHash, summary, description, consumes, provides, invariants?, state?, facts?, entry?}, {notes} or {confirm}. Nothing was written");
}

async function writeDirectoryOverview(params: OverviewParams, context: MapToolContext): Promise<MapToolResult> {
  const { store, cwd, commit, role, session, plan, author, writes, scoutDir } = context;
  const directory = directoryPath(params.directory);
  const recordWrite = (outcome: Extract<MapUse, { kind: "write" }>["outcome"]) =>
    recordMapUse(plan, [{ kind: "write", role, session, author: author.id, directory, outcome }]);
  if (writes !== undefined && !writes.includes(directory)) {
    await recordWrite("refused");
    const allowed = writes.length === 0 ? "no directory" : writes.map(directoryName).join(", ");
    return toolError(`map_write: you may write only ${allowed}; not ${directoryName(directory)}. Nothing was written`);
  }
  const { summary, description, boundaries, whereToChange } = params;
  const isReplace = summary !== undefined;
  const confirm = { store, repositoryDir: cwd, directory, base: params.base ?? null, author, commit };
  let written: WriteResult;
  try {
    written = isReplace
      ? await writeOverview({ ...confirm, parts: { summary, description, boundaries, whereToChange } })
      : await confirmOverview(confirm);
  } catch (error) {
    await recordWrite("refused");
    throw error;
  }
  if (!written.ok) {
    await recordWrite("refused");
    return toolError(`map_write: version ${params.base ?? "(none)"} is not the overview of ${directoryName(directory)} to base on: another one for your code was written since, or no such version exists; nothing was written. The one your code shows:\n\n${renderOverview(directory, written.current)}`);
  }
  await recordWrite(isReplace ? "replace" : "confirm");
  if (scoutDir !== undefined) await writtenLog(scoutDir).add({ path: directory }, author.id);
  return toolText(`${directoryName(directory)}: ${isReplace ? "replaced" : "confirmed"}, version ${written.overview.version}`, { directory, version: written.overview.version });
}

type NoteUse = { path: string; outcome: NoteOutcome };

/** Records one `note` line per use in the plan's map-use log and, for a scout, each accepted path in its written log. */
async function recordNoteUses(context: MapToolContext, uses: readonly NoteUse[]): Promise<void> {
  const { role, session, plan, author, scoutDir } = context;
  await recordMapUse(plan, uses.map((use) => ({ kind: "note" as const, role, session, author: author.id, ...use })));
  if (scoutDir === undefined) return;
  const log = writtenLog(scoutDir);
  const accepted = uses.filter((use) => use.outcome !== "refused");
  for (const { path } of accepted) await log.add({ path }, author.id);
}

/** Answers what `write` stores; when it throws, records every one of `paths` as refused and rethrows. */
async function recordingRefusal<Stored>(context: MapToolContext, paths: readonly string[], write: () => Promise<Stored>): Promise<Stored> {
  try {
    return await write();
  } catch (error) {
    await recordNoteUses(context, paths.map((path) => ({ path, outcome: "refused" })));
    throw error;
  }
}

async function writeFileNote({ file, ...note }: NoteParams, context: MapToolContext): Promise<MapToolResult> {
  const { store, cwd, author } = context;
  const entry = await recordingRefusal(context, [file], () => writeNote({ store, repositoryDir: cwd, path: file, author, ...note }));
  await recordNoteUses(context, [{ path: entry.path, outcome: "write" }]);
  return toolText(`${entry.path}: note written, version ${entry.note!.version}`, { path: entry.path, version: entry.note!.version });
}

/** Why the batch `notes` is refused as a whole, or null when its entries may be written. */
function batchRefusal(notes: readonly NoteParams[]): string | null {
  if (notes.length === 0) return "`notes` is empty";
  if (notes.length > MAX_BATCH_NOTES) return `\`notes\` holds ${notes.length} entries, at most ${MAX_BATCH_NOTES} are allowed`;
  const files = notes.map((note) => note.file);
  const repeated = files.filter((file, index) => files.indexOf(file) !== index);
  if (repeated.length > 0) return `\`notes\` names ${[...new Set(repeated)].join(", ")} more than once`;
  return null;
}

async function writeFileNotes(notes: NoteParams[], context: MapToolContext): Promise<MapToolResult> {
  const refusal = batchRefusal(notes);
  if (refusal !== null) return toolError(`map_write: ${refusal}. Nothing was written`);
  const { store, cwd, author } = context;
  const files = notes.map((note) => note.file);
  const noteWrites = notes.map(({ file, ...note }) => ({ path: file, ...note }));
  const results = await recordingRefusal(context, files, () => writeNotes({ store, repositoryDir: cwd, author, notes: noteWrites }));
  await recordNoteUses(context, results.map((result) => ({ path: result.path, outcome: "error" in result ? "refused" : "write" })));

  const written: { path: string; version: string }[] = [];
  const refused: { path: string; reason: string }[] = [];
  const answerLines: string[] = [];
  for (const result of results) {
    if ("error" in result) {
      const reason = result.error.message;
      refused.push({ path: result.path, reason });
      answerLines.push(`${result.path}: refused: ${reason}`);
    } else {
      const { version } = result.entry.note!;
      written.push({ path: result.path, version });
      answerLines.push(`${result.path}: written, version ${version}`);
    }
  }
  return toolText([`written ${written.length}, refused ${refused.length}`, ...answerLines].join("\n"), { written, refused });
}

async function confirmFileNotes(paths: string[], context: MapToolContext): Promise<MapToolResult> {
  const { store, cwd, author } = context;
  const entries = await recordingRefusal(context, paths, () => confirmNotes({ store, repositoryDir: cwd, paths, author }));
  const confirmed = entries.map((entry) => entry.path);
  await recordNoteUses(context, confirmed.map((path) => ({ path, outcome: "confirm" })));
  return toolText(`confirmed: ${confirmed.join(", ")}`, { paths: confirmed });
}

const MAP_READ: MapToolDefinition<ReadParams> = {
  label: "Map read",
  description: `Read the repository's map.
- Without params: the repository index, every directory with its summary; \`files: true\` adds each directory's files
- One directory in \`directories\` with \`files\` true or false: everything nested below it, as an index of directories with or without their files
- \`directories\` or \`files\` (a list, never both): their views at \`detail\` short, reduced or full; default full for one path, reduced for several
  - short: one line, for a directory also one per own file; reduced: all written text; full: also imports and interfaces
  - A directory's full view: its overview with version and stale reasons, its own files with their states, direct subdirectories, entry points and imports
  - A file's full view: its note with the content hash a note write passes back
  - An unknown path is answered as unknown in its entry
- \`detail: "usage"\` with a list of \`files\`: who uses each export, production and tests apart, and which tests load the file; test files and test folders can be read too
- A long answer comes in parts and its last line names those left: overviews and file lists come before interfaces, so read on only for what you still need

${NOTE_READER_GUIDANCE}`,
  promptSnippet: "Read the repository's map: the index, or the views of directories or files",
  parameters: READ_PARAMS,
};

/** The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too. */
export const MAP_TOOL_SPECS = {
  map_read: { ...MAP_READ, run: (params, context) => readMap(params, context, { role: context.role, session: context.session, run: context.author.id }, context.plan) } satisfies MapTool<ReadParams, MapToolContext>,
  map_write: {
    label: "Map write",
    description: `Write the repository's map, in exactly one mode; a refused call writes nothing.
- Overview {directory, base?, summary, description?, boundaries?, whereToChange?}: the directory's overview, written whole
  - \`base\`: the overview's version you read (a directory's full view, a refused write or a scout's first message shows it); omit when the directory had no overview
  - {directory, base} alone: confirms that the overview \`base\` names still holds
  - Refused when another overview for your code was written since \`base\`, or \`base\` names none of the directory's overviews: the answer holds the one your code shows
  - A caller limited to its own directories (a scout's \`writes\`) is refused any other
- Note {file, contentHash, summary, description, consumes, provides, invariants?, state?, facts?, entry?}: one file's note
- Notes {notes}: up to ${MAX_BATCH_NOTES} notes, each with a note's fields, written one by one (a refused one blocks no other); prefer it to write more than one note
- Confirm {confirm}: the files whose notes still hold for their content now

${OVERVIEW_WRITER_GUIDANCE}

${NOTE_WRITER_GUIDANCE}`,
    promptSnippet: "Write or confirm a directory's overview or a file's note in the repository's map",
    parameters: WRITE_PARAMS,
    run: writeMap,
  } satisfies MapTool<WriteParams, MapToolContext>,
};

/** The read-only `map_read` of the supervisor session `session`, which works for no plan or run. */
export const SUPERVISOR_MAP_READ: MapTool<ReadParams, MapLocation & { session: string }> = {
  ...MAP_READ,
  run: (params, location) => readMap(params, location, { role: "supervisor", session: location.session, run: "" }, null),
};
