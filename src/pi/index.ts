// Entry `harness-bridge/pi`: the Pi engine, answering the contract's `Engine` on Pi's own session files.
// Provides `connectPi` only, in place of `connectT3`: no t3 import, no fork package, no t3 database at runtime.
// It connects to the long-lived Pi service of the state dir (`client.ts`), starting it detached when none runs.
import { stat } from "node:fs/promises";
import { relative, resolve, isAbsolute } from "node:path";

import { EngineError, type Engine } from "harness-bridge";

import { piAgentDir } from "../places/piAgentDir";
import { connectService } from "./client";
import { PiEngine } from "./engine";
import { defaultStateDir } from "./service/paths";

const DEFAULT_PI_COMMAND = ["pi"];

/**
 * Rejects `invalid_input` for an agent dir that is no directory, a state dir inside its `sessions/` or an empty
 * `piCommand`, and `unavailable` when the service cannot be reached or started.
 */
export async function connectPi(
  options: {
    /** Pi's agent dir; its `sessions/` holds the session files the engine lists and continues. Default: `piAgentDir()`. */
    agentDir?: string;
    /** Directory of the service's own state; default `<agentDir>/harness-bridge`. Never inside `sessions/`. */
    stateDir?: string;
    /** The command that runs Pi, argv without Pi's own arguments; default `["pi"]`. Tests pass the fake Pi. */
    piCommand?: string[];
  } = {},
): Promise<Engine> {
  const agentDir = resolve(options.agentDir ?? piAgentDir());
  const stateDir = resolve(options.stateDir ?? defaultStateDir(agentDir));
  const piCommand = options.piCommand ?? DEFAULT_PI_COMMAND;
  await requireDirectory(agentDir);
  if (isInside(stateDir, resolve(agentDir, "sessions"))) {
    throw new EngineError("invalid_input", `The state dir ${stateDir} must not lie inside Pi's sessions directory`);
  }
  if (piCommand.length === 0) throw new EngineError("invalid_input", "piCommand must name the program that runs Pi");

  const connection = await connectService({ agentDir, stateDir, piCommand });
  return new PiEngine(connection);
}

async function requireDirectory(path: string): Promise<void> {
  const isDirectory = await stat(path).then(
    (stats) => stats.isDirectory(),
    () => false,
  );
  if (!isDirectory) throw new EngineError("invalid_input", `The Pi agent dir ${path} is no directory`);
}

function isInside(path: string, directory: string): boolean {
  const pathFromDirectory = relative(directory, path);
  return !pathFromDirectory.startsWith("..") && !isAbsolute(pathFromDirectory);
}
