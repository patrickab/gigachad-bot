// Type-check fixture, never run: proves that the engine contract refuses plain strings as ids and `alsoTools` on attach.
import type { Engine, HarnessId, SessionId, ToolDecision } from "harness-bridge";

export async function refusesToolsOnAttach(engine: Engine, session: SessionId): Promise<void> {
  const decide = (): ToolDecision => ({ allow: true });
  await engine.attachHooks(session, { beforeTool: { decide } });
  // @ts-expect-error which tool calls ask `decide` was fixed when the session was created
  await engine.attachHooks(session, { beforeTool: { alsoTools: ["read"], decide } });
}

export async function rejectsPlainStrings(engine: Engine): Promise<void> {
  // @ts-expect-error a plain string is no SessionId
  await engine.getSession("session");
  // @ts-expect-error a plain string is no TurnId
  await engine.awaitTurn("turn");
  // @ts-expect-error a plain string is no ImageId
  await engine.image("image");
  // @ts-expect-error a plain string is no CheckpointId
  await engine.rewind("session" as SessionId, "checkpoint");
  // @ts-expect-error one brand is not another
  await engine.getSession("harness" as HarnessId);
}
