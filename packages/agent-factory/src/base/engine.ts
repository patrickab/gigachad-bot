/**
 * The Pi engine of this process, harness-bridge's `connectPi`: the one engine gigachad serves, whose threads gigachad
 * lists when the factory keeps `connectPi`'s default dirs.
 * - Options: the `engine` key of the user-level agent configuration (`agentConfig`, `<factoryHome>/agents.yaml`);
 *   `connectPi` reaches the engine service of its state dir and starts it detached when none runs
 * - Connected once per process and reused; unconfigured or unreachable answers null. Null is not kept: a later call
 *   tries again, so a process outlives an engine that was down (unconfigured is logged once per process)
 * - Views use `viewEngine`, which answers null for a while after a failed connect: a hanging start costs seconds, and
 *   some views read session after session
 * - The tool server uses `toolServerEngine`: without the `engine` key it still connects, to the service that runs at
 *   `connectPi`'s default place, which it never starts nor replaces; a lost service is reached again by a later call
 * - Workspace lands use `connectEngine`; agents use `agentEngine` with their way (contract
 *   factory-thread-agents, decided by `agentWay` in `agents/role-child.ts`): `pi` in pi-slot hosts, `thread` on the
 *   engine, which fails when the engine cannot be reached
 * - A connection keeps its process running: an entry that runs once (`cli.ts`, `agent-call.ts`, a sync runner) ends it
 *   with `closeEngine`, else a command that read a thread answers and never exits
 *   (the configuration is read again too, so an engine configured later, as by a test's own factory home, is connected)
 */
import type { Engine } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import type { AgentWay } from "../answers.ts";
import { agentConfig, agentConfigPath } from "./settings.ts";
import { errorText, FactoryError } from "./util.ts";

export type { AgentWay };

/** How long the tool server waits for a service another process is just starting. */
const RUNNING_SERVICE_WAIT_MS = 5_000;
/** How long views take a failed connect as the answer. */
const VIEW_RETRY_AFTER_MS = 30_000;

let connection: Promise<Engine | null> | undefined;
let isUnconfiguredLogged = false;
let loggedWay: AgentWay | undefined;
let connectFailedAt = -Infinity;

/** The way of a new wave or of an agent outside a wave: `thread` only with `engine.agents: true` (agents.yaml), else `pi`. */
export function configuredWay(): AgentWay {
  return agentConfig().engine?.agents === true ? "thread" : "pi";
}

/** The engine an agent runs on; null: it runs on Pi. */
export async function agentEngine(way: AgentWay, log: (line: string) => void): Promise<Engine | null> {
  if (way !== loggedWay) log(way === "pi" ? "agents run on Pi in pi-slot hosts" : "agents run as threads of the Pi engine");
  loggedWay = way;
  if (way === "pi") return null;
  const engine = await connectEngine(log);
  if (engine === null) {
    throw new FactoryError("failed", `the agent runs as a thread of the Pi engine, which cannot be reached (key engine in ${agentConfigPath()}); it does not run on Pi instead`);
  }
  return engine;
}

/** The engine of this process; null when it is not configured or cannot be reached. */
export function connectEngine(log: (line: string) => void): Promise<Engine | null> {
  if (connection !== undefined) return connection;
  const config = agentConfig().engine;
  if (config === undefined) {
    if (!isUnconfiguredLogged) log(`no engine configured (key engine in ${agentConfigPath()})`);
    isUnconfiguredLogged = true;
    return Promise.resolve(null);
  }
  connection = connect(config, log).then((engine) => {
    if (engine === null) {
      connection = undefined;
      connectFailedAt = Date.now();
    } else {
      connectFailedAt = -Infinity;
    }
    return engine;
  });
  return connection;
}

/** The engine for a view, which neither logs nor waits on a start that failed moments ago. */
export function viewEngine(): Promise<Engine | null> {
  const hasJustFailed = Date.now() - connectFailedAt < VIEW_RETRY_AFTER_MS;
  return hasJustFailed ? Promise.resolve(null) : connectEngine(() => {});
}

/** Ends this process's connection, if it made one; the engine service and its threads stay. */
export async function closeEngine(): Promise<void> {
  const engine = await connection;
  connection = undefined;
  connectFailedAt = -Infinity;
  await engine?.close();
}

/** The configured engine, else the Pi service already running at its default place; null when it cannot be reached. */
export function toolServerEngine(log: (line: string) => void): Promise<Engine | null> {
  if (agentConfig().engine !== undefined) return connectEngine(log);
  return connect({ runningServiceOnly: { waitMs: RUNNING_SERVICE_WAIT_MS } }, log);
}

type ConnectOptions = NonNullable<Parameters<typeof connectPi>[0]>;

async function connect({ agentDir, stateDir, piCommand, runningServiceOnly }: ConnectOptions, log: (line: string) => void): Promise<Engine | null> {
  try {
    return await connectPi({ agentDir, stateDir, piCommand, runningServiceOnly });
  } catch (error) {
    log(`the Pi engine cannot be reached (${errorText(error)})`);
    return null;
  }
}
