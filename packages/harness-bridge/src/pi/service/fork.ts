// Operation group of `fork` (capability `fork`, contract `pi-session-tree`, "Fork").
// - The service writes the fork's session file itself, as Pi's own fork writes one: beside the source's file, named
//   `<timestamp>_<id>.jsonl`, a header with `parentSession` = the source's path as the catalogue holds it (the
//   catalogue derives the fork's `parent` from it), then the source's active branch from the root to the cut, every
//   entry unchanged (ids, `parentId`s, timestamps, turn markers, so turn keys carry over)
// - The cut: the end of the checkpoint's turn, without one the end of the last ended turn, without any ended turn the
//   entries before the first turn. The turn running here has no checkpoint, so a fork never holds a part of it
// - The source is only read: no entry, no leaf move, its Pi process untouched. So forking while it runs is allowed
// - A source held by a Pi outside the service refuses `conflict` / `open_elsewhere` (contract `pi-engine`, "One
//   writer"): the fork reads it under its writer lock, whose check decides that. Not while a turn runs here: the turn
//   holds that lock until it ends, and the service is then the source's one writer. No Pi process is started
// - The fork gets a fresh id and the source's stored setup; workspace, model and thinking level are what its copied
//   entries name, i.e. those at the cut: no `model_change` is appended. The fork of a read-only session is read-only
// - Not copied: the source's marks (they are keyed by session id, a fork starts unmarked)
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `FORK_METHODS`. The cut is `checkpoints.ts`'s.
import { writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

import type { CheckpointId, SessionId, SessionSummary } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import { activeBranch, type PiEntry, type PiSessionHeader } from "../sessionFile";
import { TURN_MARKER_TYPE } from "../transcriptItems";
import { checkpointsOf, cutOfCheckpoint } from "./checkpoints";
import { SESSION_FORMAT_VERSION, sessionFileName, type Sessions } from "./sessions";
import type { OperationGroup } from "./sessionMethods";
import type { ServiceApi } from "./server";

/** The service method of the `Engine` operation of the same name. */
export const FORK_METHODS = {
  fork: "sessions.fork",
} as const;

/** Without `checkpoint` the fork is of the whole session. */
export type ForkInput = { id: SessionId; checkpoint?: CheckpointId };

const fork: OperationGroup = {
  capabilities: ["fork"],
  methods: [FORK_METHODS.fork],
  register: ({ service, sessions }) => {
    service.registerMethod(FORK_METHODS.fork, (input: ForkInput) => forkSession(service, sessions, input));
  },
};

export default fork;

/**
 * Writes the fork of `input.id` at its cut as a new session and announces it. Rejects `not_found` for an unknown
 * session or checkpoint, `conflict` / `open_elsewhere` while a Pi outside the service holds the source.
 */
async function forkSession(service: ServiceApi, sessions: Sessions, input: ForkInput): Promise<SessionSummary> {
  const source = await sessions.sessionOnDisk(input.id);
  const writeForkFile = () => writeFork(service, sessions, source, input);
  const isTurnRunningHere = sessions.runningTurnOf(input.id) !== undefined;
  const file = isTurnRunningHere ? await writeForkFile() : await service.withSessionWriter(source, writeForkFile);
  return sessions.sessionFileAdded(file);
}

/** Writes the fork's session file and setup; answers the file's path. */
async function writeFork(
  service: ServiceApi,
  sessions: Sessions,
  source: CatalogueEntry,
  input: ForkInput,
): Promise<string> {
  const { header: sourceHeader, entries } = await sessions.sessionFiles.read(source.file);
  const conversation = conversationUpToCut(input, activeBranch(entries), sessions.runningTurnOf(input.id)?.key);

  const id = crypto.randomUUID() as SessionId;
  const createdAt = new Date().toISOString();
  const file = join(dirname(source.file), sessionFileName(createdAt, id));
  const header: PiSessionHeader = {
    type: "session",
    version: SESSION_FORMAT_VERSION,
    id,
    timestamp: createdAt,
    cwd: sourceHeader.cwd,
    readOnly: sourceHeader.readOnly,
    parentSession: source.file,
  };
  const setup = await sessions.setupOf(input.id);
  await service.withSessionWriter({ id, file, workspace: sourceHeader.cwd, createdAt }, async () => {
    if (setup !== undefined) await sessions.storeSetup(id, setup);
    await writeFile(file, sessionFileContent(header, conversation), { flag: "wx" });
  });
  return file;
}

/** The source's active branch `branch` from the root to the fork's cut. */
function conversationUpToCut(input: ForkInput, branch: PiEntry[], runningTurnKey: string | undefined): PiEntry[] {
  const checkpoint = input.checkpoint ?? checkpointsOf(input.id, branch, runningTurnKey).at(-1)?.id;
  if (checkpoint === undefined) return entriesBeforeFirstTurn(branch);
  return cutOfCheckpoint(input.id, branch, checkpoint, runningTurnKey).conversation;
}

/** The entries before the first turn's start: its turn marker, or the user message opening a terminal Pi's turn. */
function entriesBeforeFirstTurn(branch: PiEntry[]): PiEntry[] {
  const isTurnStart = (entry: PiEntry) =>
    (entry.type === "custom" && entry.customType === TURN_MARKER_TYPE) ||
    (entry.type === "message" && entry.message.role === "user");
  const firstTurnStart = branch.findIndex(isTurnStart);
  return firstTurnStart === -1 ? branch : branch.slice(0, firstTurnStart);
}

function sessionFileContent(header: PiSessionHeader, entries: readonly PiEntry[]): string {
  const lines = [header, ...entries].map((line) => JSON.stringify(line));
  return `${lines.join("\n")}\n`;
}
