// Entry `harness-bridge/pi`: connects a program to Pi's sessions as the contract's `Engine`, and gives it the logins of
// Pi's model providers, of further Claude subscriptions and of connectors.
import { stat } from "node:fs/promises";
import { join, resolve } from "node:path";

import { EngineError, type AgentHarness, type ConnectorLogins, type Engine } from "harness-bridge";

import { piAgentDir } from "../places/piAgentDir";
import { connectService, type ServiceOptions } from "./client";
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

/** Without the access to the stored logins that only this package has. */
export const piConnectorLogins: (options?: { agentDir?: string }) => ConnectorLogins = piConnectorCredentials;

/**
 * Connects to the Pi service of the state dir. Rejects `invalid_input` for directories it cannot use or an empty
 * `piCommand`, and `unavailable` when no service can be reached or started.
 */
export async function connectPi(
  options: {
    /** Pi's agent dir: its logins, models and settings. Default: `piAgentDir()`. */
    agentDir?: string;
    /**
     * The session files the engine lists, continues and creates; default `<agentDir>/sessions`. Another one needs a
     * `stateDir` of its own too.
     */
    sessionsDir?: string;
    /** Directory of the service's own state; default `<agentDir>/harness-bridge`. Never inside the sessions dir. */
    stateDir?: string;
    /** The command that runs Pi, argv without Pi's own arguments; default `["pi"]`. */
    piCommand?: string[];
  } & ServiceOptions = {},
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
  return new PiEngine(await connectService(launch, options));
}

async function requireDirectory(path: string): Promise<void> {
  const isDirectory = await stat(path).then(
    (stats) => stats.isDirectory(),
    () => false,
  );
  if (!isDirectory) throw new EngineError("invalid_input", `The Pi agent dir ${path} is no directory`);
}
