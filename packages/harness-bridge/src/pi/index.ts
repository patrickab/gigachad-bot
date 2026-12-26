// Entry `harness-bridge/pi`: the Pi engine, answering the contract's `Engine` on Pi's own session files.
// Provides `connectPi`, `piAgentHarness` (what the agent layers of contract `agent-definition` must know about Pi),
// `providerLogins` (the logins of Pi's model providers) and `claudeAccountLogin` (a further Claude subscription), both
// of `providerLogins.ts`, `piConnectorLogins` (the logins of connectors, of `connectorLogins.ts`) and `TURN_LEFT_WITHOUT_END`: the failed result of a turn whose Pi process is gone, which also
// ends the turns of a service that stopped.
// It connects to the long-lived Pi service of the state dir (`client.ts`). By default the caller's process starts it
// (detached, in the caller's cgroup) when none runs and replaces an older idle one; with `runningServiceOnly` it does
// neither and relies on another process to do it. With `replaceOutdatedSources` a service started from other sources
// than this process counts as older, while this process itself is current: for one client per state dir, since two from
// different checkouts would replace each other's. With `ownService` the service it starts ends with the caller's process
// group instead of outliving it.
import { stat } from "node:fs/promises";
import { join, resolve } from "node:path";

import { EngineError, type AgentHarness, type ConnectorLogins, type Engine } from "harness-bridge";

import { piAgentDir } from "../places/piAgentDir";
import { connectService, type OwnService, type RunningServiceOnly } from "./client";
import { piConnectorLogins as piConnectorCredentials } from "./connectorLogins";
import { PI_BARE_HARNESS, PI_BUILTIN_TOOLS } from "./definition";
import { PiEngine } from "./engine";
import { defaultSessionsDir, defaultStateDir, isInside } from "./wire/paths";

export { claudeAccountLogin, providerLogins } from "./providerLogins";
export { TURN_LEFT_WITHOUT_END } from "./wire/operations";

const DEFAULT_PI_COMMAND = ["pi"];

export const piAgentHarness: AgentHarness = {
  id: PI_BARE_HARNESS,
  builtinTools: PI_BUILTIN_TOOLS,
  globalInstructionFiles: () => [join(piAgentDir(), "AGENTS.md")],
};

/** The connector logins in Pi's agent dir, without the access to them that only `src/pi` has. */
export const piConnectorLogins: (options?: { agentDir?: string }) => ConnectorLogins = piConnectorCredentials;

/**
 * Rejects `invalid_input` for an agent dir that is no directory, a state dir inside the sessions dir or an
 * empty `piCommand`, and `unavailable` when the service cannot be reached or started, or none came up in time with
 * `runningServiceOnly`.
 */
export async function connectPi(
  options: {
    /** Pi's agent dir: its logins, models and settings. Default: `piAgentDir()`. */
    agentDir?: string;
    /**
     * Holds the session files the engine lists, continues and creates; default Pi's own `<agentDir>/sessions`. Another
     * one needs a state dir of its own too: a service serves one sessions dir.
     */
    sessionsDir?: string;
    /** Directory of the service's own state; default `<agentDir>/harness-bridge`. Never inside the sessions dir. */
    stateDir?: string;
    /** The command that runs Pi, argv without Pi's own arguments; default `["pi"]`. Tests pass the fake Pi. */
    piCommand?: string[];
    /**
     * Never start or replace the service, now or at a later reconnect: wait up to `waitMs` for the one another process
     * starts, and use an older one as it is. Default: start and replace.
     */
    runningServiceOnly?: RunningServiceOnly;
    /**
     * Replace an idle service started from other sources than this process, but nothing once this process's sources
     * changed on disk: a process started after the change replaces the service then. Set it in one client of a state
     * dir only (clients of different checkouts would replace each other's service in turns) and connect with it right
     * at the process's start, when its own sources are recorded. Default: false. Without effect beside
     * `runningServiceOnly`.
     */
    replaceOutdatedSources?: boolean;
    /** A service this client starts belongs to it, see `OwnService`. Default: it outlives this process. */
    ownService?: OwnService;
  } = {},
): Promise<Engine> {
  const agentDir = resolve(options.agentDir ?? piAgentDir());
  const sessionsDir = resolve(options.sessionsDir ?? defaultSessionsDir(agentDir));
  const stateDir = resolve(options.stateDir ?? defaultStateDir(agentDir));
  const piCommand = options.piCommand ?? DEFAULT_PI_COMMAND;
  await requireDirectory(agentDir);
  if (isInside(stateDir, sessionsDir)) {
    throw new EngineError("invalid_input", `The state dir ${stateDir} must not lie inside the sessions directory ${sessionsDir}`);
  }
  if (piCommand.length === 0) throw new EngineError("invalid_input", "piCommand must name the program that runs Pi");

  const launch = { agentDir, sessionsDir, stateDir, piCommand };
  const { runningServiceOnly, replaceOutdatedSources, ownService } = options;
  const connection = await connectService(launch, runningServiceOnly, replaceOutdatedSources, ownService);
  return new PiEngine(connection);
}

async function requireDirectory(path: string): Promise<void> {
  const isDirectory = await stat(path).then(
    (stats) => stats.isDirectory(),
    () => false,
  );
  if (!isDirectory) throw new EngineError("invalid_input", `The Pi agent dir ${path} is no directory`);
}
