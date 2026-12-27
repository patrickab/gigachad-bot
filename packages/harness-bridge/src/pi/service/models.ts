// The models `pi-bare` offers, read from Pi's `get_available_models` (contract `pi-facts`): ids `<provider>/<id>`, and
// thinking levels derived from each model (a `reasoning` model has off..high,
// plus xhigh / max where its `thinkingLevelMap` maps them, minus levels it maps to null).
// - Asked of a short-lived Pi process (`--mode rpc --no-session`, the user's agent dir, cwd the state dir) that is
//   closed right after; the answer is kept for the service's lifetime, a failed attempt is not
// - That Pi loads all of the user's extensions, since one of them may offer models: it needs seconds on a busy machine.
//   So the service asks as it starts, before anyone waits, and no answer waits for the process to end
// - `close` ends a process still running, so that none outlives the service
// Used by the session methods (`sessionMethods.ts`) for `harnesses` and `createSession`'s model check.
import { EngineError, type Model, type ModelId, type ThinkingLevel } from "harness-bridge";

import { definedValues } from "../launch";
import { PiProcess } from "../piProcess";
import type { ServiceSettings } from "../wire/serviceLaunch";

const PI_THINKING_LEVELS: readonly ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];
/** Levels a model offers only when its `thinkingLevelMap` names them. */
const OPT_IN_THINKING_LEVELS: ReadonlySet<ThinkingLevel> = new Set(["xhigh", "max"]);

type PiAvailableModel = {
  provider: string;
  id: string;
  name?: string;
  contextWindow?: number;
  reasoning?: boolean;
  thinkingLevelMap?: Record<string, unknown>;
};

export class ModelList {
  private models: Promise<Model[]> | null = null;
  /** The Pi process of the latest attempt, still running or ended. */
  private piProcess: PiProcess | null = null;

  constructor(private readonly settings: ServiceSettings) {}

  /** Pi's available models; rejects `unavailable` when Pi cannot be asked. */
  list(): Promise<Model[]> {
    this.models ??= this.askPi().catch((error: unknown) => {
      this.models = null;
      const reason = error instanceof Error ? error.message : String(error);
      throw new EngineError("unavailable", `Pi's models cannot be listed: ${reason}`);
    });
    return this.models;
  }

  /** The model `id` names; `invalid_input` for one Pi does not offer. */
  async find(id: ModelId): Promise<Model> {
    const model = (await this.list()).find((candidate) => candidate.id === id);
    if (model === undefined) throw new EngineError("invalid_input", `Pi offers no model ${id}`);
    return model;
  }

  /** Resolves once no process that was asked for the models runs any more. */
  async close(): Promise<void> {
    await this.piProcess?.close();
  }

  private async askPi(): Promise<Model[]> {
    const piProcess = startModelLister(this.settings);
    this.piProcess = piProcess;
    try {
      const { models } = await piProcess.request<{ models: PiAvailableModel[] }>({ type: "get_available_models" });
      return models.map(modelOf);
    } finally {
      void piProcess.close();
    }
  }
}

function startModelLister({ piCommand, agentDir, stateDir }: ServiceSettings): PiProcess {
  const [command, ...commandArguments] = piCommand;
  return PiProcess.start({
    command: command!,
    args: [...commandArguments, "--mode", "rpc", "--no-session", "--agent-dir", agentDir],
    env: definedValues(process.env),
    cwd: stateDir,
  });
}

function modelOf(model: PiAvailableModel): Model {
  const id = `${model.provider}/${model.id}`;
  return {
    id: id as ModelId,
    label: model.name ?? id,
    contextWindow: model.contextWindow ?? null,
    thinkingLevels: thinkingLevelsOf(model),
  };
}

function thinkingLevelsOf(model: PiAvailableModel): ThinkingLevel[] {
  if (model.reasoning !== true) return [];
  return PI_THINKING_LEVELS.filter((level) => {
    const mapped = model.thinkingLevelMap?.[level];
    if (mapped === null) return false;
    return !OPT_IN_THINKING_LEVELS.has(level) || mapped !== undefined;
  });
}
