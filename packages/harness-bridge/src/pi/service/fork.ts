// Forks a session: a new session holding the source's active branch up to a checkpoint, by default the end of the last
// ended turn. The source is only read, so it may be forked while it runs; its marks are not copied.
import { writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

import type { SessionId, SessionSummary } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import { markNewSession } from "../marks";
import { activeBranch, type PiEntry, type PiSessionHeader } from "../sessionFile";
import { TURN_MARKER_TYPE } from "../transcriptItems";
import { FORK_METHODS, OPERATIONS, type ForkInput } from "../wire/operations";
import { checkpointsOf, cutOfCheckpoint } from "./checkpoints";
import { SESSION_FORMAT_VERSION, sessionFileName, type Sessions } from "./sessions";
import type { OperationGroup } from "./sessionMethods";
import type { ServiceApi } from "./server";

const fork: OperationGroup = {
  ...OPERATIONS.fork,
  register: ({ service, sessions }) => {
    service.registerMethod(FORK_METHODS.fork, (input) => forkSession(service, sessions, input));
  },
};

export default fork;

/**
 * Rejects `not_found` for an unknown session or checkpoint, `conflict` / `open_elsewhere` while a Pi outside the service
 * holds the source.
 */
export async function forkSession(service: ServiceApi, sessions: Sessions, input: ForkInput): Promise<SessionSummary> {
  const source = await sessions.sessionOnDisk(input.id);
  const writeForkFile = () => writeForkedSessionFile(service, sessions, source, input);
  const isTurnRunningHere = sessions.runningTurnOf(input.id) !== undefined;
  // A running turn holds the source's writer lock until it ends
  const file = isTurnRunningHere ? await writeForkFile() : await service.withSessionWriter(source, writeForkFile);
  return sessions.sessionFileAdded(file);
}

async function writeForkedSessionFile(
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
    await markNewSession(service.stateDir, id, input.visibility);
    await writeFile(file, sessionFileContent(header, conversation), { flag: "wx" });
  });
  return file;
}

function conversationUpToCut(input: ForkInput, branch: PiEntry[], runningTurnKey: string | undefined): PiEntry[] {
  const checkpoint = input.checkpoint ?? checkpointsOf(input.id, branch, runningTurnKey).at(-1)?.id;
  if (checkpoint === undefined) return entriesBeforeFirstTurn(branch);
  return cutOfCheckpoint(input.id, branch, checkpoint, runningTurnKey).conversation;
}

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
