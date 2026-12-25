/**
 * The Pi engine of this process, harness-bridge's `connectPi`: the one engine gigachad serves, whose threads gigachad
 * lists when the factory keeps `connectPi`'s default dirs.
 * - Options: the `engine` key of the user-level agent configuration (`agentConfig`, `<factoryHome>/agents.yaml`);
 *   `connectPi` reaches the engine service of its state dir and starts it detached when none runs
 * - Connected once per process and reused; unconfigured or unreachable answers null, logged once per process
 * - The tool server uses `toolServerEngine`: without the `engine` key it still connects, to the service that runs at
 *   `connectPi`'s default place, which it never starts nor replaces; a lost service is reached again by a later call
 * - Workspace lands and transcripts use `connectEngine`; agents use `agentEngine`, which connects
 *   only with `engine.agents: true`, else agents run on Pi in pi-slot hosts
 * - Unconfigured is not kept: the configuration is read again on the next call, so an engine configured later (a test's
 *   own factory home) is connected then
 */
import type { Engine } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import { agentConfig, agentConfigPath, type EngineConfig } from "./settings.ts";
import { errorText } from "./util.ts";

/** How long the tool server waits for a service another process is just starting. */
const RUNNING_SERVICE_WAIT_MS = 5_000;
const PI_AGENTS = "agents run on Pi in pi-slot hosts";

let connection: Promise<Engine | null> | undefined;
let isUnconfiguredLogged = false;
let loggedAgentCase: string | undefined;

/** The engine agents run on as threads: null unless `engine.agents` is true and the engine is reached. */
export async function agentEngine(log: (line: string) => void): Promise<Engine | null> {
  const config = agentConfig().engine;
  const engine = config?.agents === true ? await connectEngine(log) : null;
  const agentCase = engine !== null ? "agents run as threads of the Pi engine" : `${PI_AGENTS}${piReason(config)}`;
  if (agentCase !== loggedAgentCase) log(agentCase);
  loggedAgentCase = agentCase;
  return engine;
}

function piReason(config: EngineConfig | undefined): string {
  if (config === undefined) return ` (no engine configured in ${agentConfigPath()})`;
  if (!config.agents) return ` (engine.agents is not true in ${agentConfigPath()})`;
  return " (the Pi engine cannot be reached)";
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
  connection = connect(config, log);
  return connection;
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
