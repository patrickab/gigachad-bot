// What the Pi engine's tests do to set up and follow sessions on the fake Pi: connect, create a session, send a text,
// find a session's file and wait for a condition.
import type { Engine, HarnessId, ModelId, SessionId, TurnId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { FAKE_PI_MODEL, fakePiNativeCommand } from "./fakePi";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const WAIT_LIMIT_MS = 10_000;
const POLL_INTERVAL_MS = 20;

type SessionInput = Parameters<Engine["createSession"]>[0];
type Delivery = Parameters<Engine["send"]>[1]["delivery"];

export function connectFakePi(directories: { agentDir: string; stateDir: string }): Promise<Engine> {
  return connectPi({ ...directories, piCommand: fakePiNativeCommand() });
}

export async function createFakeSession(
  engine: Engine,
  setup: Pick<SessionInput, "agent" | "workspace" | "thinking" | "hooks">,
): Promise<SessionId> {
  return (await engine.createSession({ ...setup, harness: PI_BARE, model: MODEL })).id;
}

export function sendText(engine: Engine, session: SessionId, text: string, delivery?: Delivery): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text }], ...(delivery === undefined ? {} : { delivery }) });
}

/** The session's file below `agentDir`; throws unless there is exactly one. */
export async function findSessionFile(agentDir: string, session: SessionId): Promise<string> {
  const pattern = new Bun.Glob(`sessions/**/*_${session}.jsonl`);
  const files = await Array.fromAsync(pattern.scan({ cwd: agentDir, absolute: true }));
  if (files.length !== 1) throw new Error(`Expected one session file of ${session} below ${agentDir}, found ${files.length}`);
  return files[0]!;
}

export async function waitFor(condition: () => Promise<boolean>, what = "the awaited condition holds"): Promise<void> {
  const deadline = Date.now() + WAIT_LIMIT_MS;
  while (!(await condition())) {
    if (Date.now() > deadline) throw new Error(`Timed out waiting until ${what}`);
    await Bun.sleep(POLL_INTERVAL_MS);
  }
}
