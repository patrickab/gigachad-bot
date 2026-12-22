// Consumer type-check fixture for contract `pi-engine`, checked by `bun run types` only (never run).
// Imports from `harness-bridge` and `harness-bridge/pi` alone: `connectPi` answers an `Engine` with the options a
// consumer and the test rig pass, and a refused write narrows to the `open_elsewhere` conflict.
import { EngineError, type Engine, type SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

export function connectToFakePi(agentDir: string, stateDir: string, fakePiPath: string): Promise<Engine> {
  const engine: Promise<Engine> = connectPi({ agentDir, stateDir, piCommand: ["bun", fakePiPath] });
  return engine;
}

export function connectWithDefaults(): Promise<Engine> {
  return connectPi();
}

export async function isHeldByTerminal(engine: Engine, session: SessionId): Promise<boolean> {
  try {
    await engine.send(session, { message: [{ type: "text", text: "hello" }] });
    return false;
  } catch (error) {
    return error instanceof EngineError && error.code === "conflict" && error.conflict === "open_elsewhere";
  }
}
