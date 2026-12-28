// Gives an idle session another workspace, writable or read-only, by rewriting the header line of its session file.
// Rejects `conflict` while a turn runs or a Pi outside the service holds the session.
import { readFile } from "node:fs/promises";

import { EngineError, type SessionId, type SessionSummary } from "harness-bridge";

import { writeFileByRename } from "../files";
import type { PiSessionHeader } from "../sessionFile";
import { MOVE_SESSION_METHODS, OPERATIONS } from "../wire/operations";
import type { OperationGroup } from "./sessionMethods";
import { requireWorkspace, type Sessions } from "./sessions";
import type { ServiceApi } from "./server";

const moveSession: OperationGroup = {
  ...OPERATIONS.moveSession,
  register: ({ service, sessions }) => {
    service.registerMethod(MOVE_SESSION_METHODS.moveSession, ({ id, workspace }) =>
      move(service, sessions, id, { cwd: workspace }),
    );
    service.registerMethod(MOVE_SESSION_METHODS.moveSessionReadOnly, ({ id, workspace }) =>
      move(service, sessions, id, { cwd: workspace, readOnly: true }),
    );
  },
};

export default moveSession;

type SessionPlace = Pick<PiSessionHeader, "cwd" | "readOnly">;

async function move(service: ServiceApi, sessions: Sessions, id: SessionId, place: SessionPlace): Promise<SessionSummary> {
  const session = await sessions.sessionOnDisk(id);
  await requireWorkspace(place.cwd);
  refuseWhileRunning(sessions, id);
  await service.withSessionWriter(session, async () => {
    // A turn may have been recorded while this waited for the lock; it waits for the lock in turn.
    refuseWhileRunning(sessions, id);
    await sessions.liveSessionOf(id)?.close();
    await rewritePlace(session.file, place);
    sessions.sessionFiles.forget(session.file);
  });
  return sessions.sessionFileAdded(session.file);
}

function refuseWhileRunning(sessions: Sessions, id: SessionId): void {
  if (sessions.runningTurnOf(id) === undefined) return;
  throw new EngineError("conflict", `Session ${id} is running a turn`, undefined, undefined, "running");
}

async function rewritePlace(file: string, { cwd, readOnly }: SessionPlace): Promise<void> {
  const content = await readFile(file, "utf8");
  const headerEnd = content.indexOf("\n");
  const header = JSON.parse(content.slice(0, headerEnd)) as PiSessionHeader;
  await writeFileByRename(file, `${JSON.stringify({ ...header, cwd, readOnly })}${content.slice(headerEnd)}`);
}
