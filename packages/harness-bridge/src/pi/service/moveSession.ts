// Operation group of `moveSession`: giving an idle session another workspace. No capability gates it.
// - Pi reads a session's working folder from the header of its file (`cwd`) and nowhere else, so the move rewrites that
//   one line, by rename: a crash leaves the old file or the new one, never half of one. Every entry stays byte for byte
// - The file keeps its path, although Pi's default folder is named after the workspace: a fork's `parentSession` names
//   the path, and the catalogue finds a session by its header
// - Runs under the writer lock with the session's Pi process closed: a process holds the old folder for its life and
//   would append to the replaced file. A running turn refuses `conflict` / `running`, a Pi outside the service
//   `conflict` / `open_elsewhere`
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `MOVE_SESSION_METHODS`.
import { readFile } from "node:fs/promises";

import { EngineError, type SessionId, type SessionSummary } from "harness-bridge";

import { writeFileByRename } from "../files";
import type { PiSessionHeader } from "../sessionFile";
import type { OperationGroup } from "./sessionMethods";
import { requireWorkspace, type Sessions } from "./sessions";
import type { ServiceApi } from "./server";

/** The service method of the `Engine` operation of the same name. */
export const MOVE_SESSION_METHODS = {
  moveSession: "sessions.moveSession",
} as const;

export type MoveSessionInput = { id: SessionId; workspace: string };

const moveSession: OperationGroup = {
  capabilities: [],
  methods: [MOVE_SESSION_METHODS.moveSession],
  register: ({ service, sessions }) => {
    service.registerMethod(MOVE_SESSION_METHODS.moveSession, (input: MoveSessionInput) => move(service, sessions, input));
  },
};

export default moveSession;

async function move(service: ServiceApi, sessions: Sessions, { id, workspace }: MoveSessionInput): Promise<SessionSummary> {
  const session = await sessions.sessionOnDisk(id);
  await requireWorkspace(workspace);
  refuseWhileRunning(sessions, id);
  await service.withSessionWriter(session, async () => {
    // A turn may have been recorded while this waited for the lock; it waits for the lock in turn.
    refuseWhileRunning(sessions, id);
    await sessions.liveSessionOf(id)?.close();
    await rewriteWorkspace(session.file, workspace);
    sessions.sessionFiles.forget(session.file);
  });
  return sessions.sessionFileAdded(session.file);
}

function refuseWhileRunning(sessions: Sessions, id: SessionId): void {
  if (sessions.runningTurnOf(id) === undefined) return;
  throw new EngineError("conflict", `Session ${id} is running a turn`, undefined, undefined, "running");
}

async function rewriteWorkspace(file: string, workspace: string): Promise<void> {
  const content = await readFile(file, "utf8");
  const headerEnd = content.indexOf("\n");
  const header = JSON.parse(content.slice(0, headerEnd)) as PiSessionHeader;
  await writeFileByRename(file, `${JSON.stringify({ ...header, cwd: workspace })}${content.slice(headerEnd)}`);
}
