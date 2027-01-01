/**
 * The Pi engine of this process, harness-bridge's `connectPi`: the one engine gigachad serves. Every agent of the
 * factory is a thread of it, created hidden (`agents/thread-launch.ts`), so it is in none of the owner's session lists.
 * - Options: the `engine` key of the user-level agent configuration (`agentConfig`, `<factoryHome>/agents.yaml`);
 *   `connectPi` reaches the engine service of its state dir and starts it detached when none runs. Without the key it
 *   uses the service already running at `connectPi`'s default place, which it never starts nor replaces
 * - Without a configured `agentDir` the agent dir is the one holding the factory home: a harness-bridge session, whose
 *   processes have its private `PI_CODING_AGENT_DIR`, links only `factory` to the user's
 * - Connected once per process and reused; unreachable answers null. Null is not kept: a later call tries again, so a
 *   process outlives an engine that was down
 * - Views use `viewEngine`, which without the `engine` key answers null at once while no service serves, and with it
 *   answers null for a while after a failed connect: a hanging start costs seconds, and some views read session after
 *   session
 * - Agents use `agentEngine`, which fails when the engine cannot be reached
 * - `harness-bridge/pi` is loaded on the first connect: most commands of the CLI read without an engine
 * - A connection keeps its process running: an entry that runs once (`cli.ts`, `agent-call.ts`, a sync runner) ends it
 *   with `closeEngine`, else a command that read a thread answers and never exits.
 *   A connect after that reads the configuration again, so an engine configured meanwhile, as by a test's own factory
 *   home, is the one connected
 */
import { dirname } from "node:path";
import type { Engine } from "harness-bridge";
import type { connectPi } from "harness-bridge/pi";
import { factoryHome } from "./home.ts";
import { agentConfig, agentConfigPath } from "./settings.ts";
import { errorText, FactoryError } from "./util.ts";

/**
 * How long a connect without the `engine` key waits for a service another process is just starting.
 * `FACTORY_ENGINE_WAIT_MS` (tests only) sets it: most tests have no service, and each connect would wait in full.
 */
const runningServiceWaitMs = (): number => Number(process.env.FACTORY_ENGINE_WAIT_MS) || 5_000;
/** How long views take a failed connect as the answer. */
const VIEW_RETRY_AFTER_MS = 30_000;

let connection: Promise<Engine | null> | undefined;
let connectFailedAt = -Infinity;
/** The connect for views under way, which `closeEngine` has to wait for. */
let viewConnect: Promise<Engine | null> | undefined;

/** The engine an agent runs on. */
export async function agentEngine(log: (line: string) => void): Promise<Engine> {
  let failure = "";
  const engine = await connectEngine((line) => {
    failure = `: ${line}`;
    log(line);
  });
  if (engine === null) {
    throw new FactoryError("failed", `the agent runs as a thread of the Pi engine, which cannot be reached (key engine in ${agentConfigPath()})${failure}`);
  }
  return engine;
}

/** The engine of this process; null when it cannot be reached. */
export function connectEngine(log: (line: string) => void): Promise<Engine | null> {
  if (connection !== undefined) return connection;
  const options = agentConfig().engine ?? { runningServiceOnly: { waitMs: runningServiceWaitMs() } };
  connection = connect({ agentDir: dirname(factoryHome()), ...options }, log).then((engine) => {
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

/** The engine for a view, which neither logs, waits for a service nor retries a configured one that just failed. */
export async function viewEngine(): Promise<Engine | null> {
  if (connection !== undefined) return connection;
  viewConnect ??= connectForView().finally(() => (viewConnect = undefined));
  return viewConnect;
}

async function connectForView(): Promise<Engine | null> {
  if (agentConfig().engine === undefined) {
    if (!(await isServiceRunning())) return null;
  } else if (Date.now() - connectFailedAt < VIEW_RETRY_AFTER_MS) {
    return null;
  }
  return connectEngine(() => {});
}

/** Tries once, on a connection of its own: one that does not wait must never become the process's. */
async function isServiceRunning(): Promise<boolean> {
  const probe = await connect({ agentDir: dirname(factoryHome()), runningServiceOnly: { waitMs: 0 } }, () => {});
  await probe?.close();
  return probe !== null;
}

/** Ends this process's connection, if it made one; the engine service and its threads stay. */
export async function closeEngine(): Promise<void> {
  // A view still asking connects afterwards; its failure is the view's to report.
  await viewConnect?.catch(() => null);
  const engine = await connection;
  connection = undefined;
  connectFailedAt = -Infinity;
  await engine?.close();
}

type ConnectOptions = NonNullable<Parameters<typeof connectPi>[0]>;

async function connect({ agentDir, stateDir, piCommand, runningServiceOnly }: ConnectOptions, log: (line: string) => void): Promise<Engine | null> {
  try {
    const pi = await import("harness-bridge/pi");
    return await pi.connectPi({ agentDir, stateDir, piCommand, runningServiceOnly });
  } catch (error) {
    log(`the Pi engine cannot be reached (${errorText(error)})`);
    return null;
  }
}
