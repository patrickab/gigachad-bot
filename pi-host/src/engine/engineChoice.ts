/**
 * The agent engine pi-host serves, chosen once at start from `GIGACHAD_ENGINE` (contract engine-choice, "The setting").
 *
 * - Consumes: the setting's value, the t3 connection (`connectEngine`), harness-bridge's `connectPi` (defaults: Pi's
 *   agent dir, state dir `<agentDir>/harness-bridge`; it starts a detached Pi engine service itself when none runs)
 * - Provides: `chooseEngine`, giving `server.ts` the bridge's `connect` and the config versions file of the engine
 *
 * `t3` (also unset or empty) connects t3 as before; `pi` the `PiThreadsEngine` over Pi and the t3 connection, which
 * keeps its thread mapping in `pi-engine-threads.json` beside the config versions. Any other value throws, naming both.
 * Config versions are kept per engine, so a version applied on t3 never suppresses the first `setAgent` on Pi: t3 keeps
 * `thread-config-versions.json`, Pi gets `thread-config-versions.pi.json`.
 */
import { join } from "node:path";
import type { Engine } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import { connectEngine } from "./index.ts";
import { PI_THREADS_FILE, PiThreadsEngine } from "./piThreads.ts";

export type EngineKind = "t3" | "pi";

const ENGINE_KINDS: readonly EngineKind[] = ["t3", "pi"];
const CONFIG_VERSIONS_FILES: Record<EngineKind, string> = {
  t3: "thread-config-versions.json",
  pi: "thread-config-versions.pi.json",
};

export type EngineConnectors = { connectT3: () => Promise<Engine>; connectPi: () => Promise<Engine> };

export type EngineChoice = {
  kind: EngineKind;
  /** The bridge's `connect`. */
  connect: () => Promise<Engine>;
  /** Each thread's last applied config version on this engine. */
  configVersionsPath: string;
};

const DEFAULT_CONNECTORS: EngineConnectors = { connectT3: connectEngine, connectPi: () => connectPi() };

/** The engine `setting` names, with its state files in `stateDirectory`. */
export function chooseEngine(setting: string | undefined, stateDirectory: string, connectors: EngineConnectors = DEFAULT_CONNECTORS): EngineChoice {
  const kind = engineKind(setting);
  const configVersionsPath = join(stateDirectory, CONFIG_VERSIONS_FILES[kind]);
  if (kind === "t3") return { kind, connect: connectors.connectT3, configVersionsPath };
  const mappingPath = join(stateDirectory, PI_THREADS_FILE);
  const connect = async () => new PiThreadsEngine({ pi: await connectors.connectPi(), connectT3: connectors.connectT3, mappingPath });
  return { kind, connect, configVersionsPath };
}

function engineKind(setting: string | undefined): EngineKind {
  const value = setting || "t3";
  if (!ENGINE_KINDS.includes(value as EngineKind)) {
    throw new Error(`GIGACHAD_ENGINE must be "t3" or "pi" (unset means "t3"), got "${value}"`);
  }
  return value as EngineKind;
}
