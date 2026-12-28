// The models Pi offers and their thinking levels, asked of a short-lived Pi process and kept for the service's lifetime.
import { EngineError, type Model, type ModelId, type ThinkingLevel } from "harness-bridge";

import { definedValues } from "../launch";
import { PiProcess } from "../piProcess";
import type { ServiceSettings } from "../wire/serviceLaunch";
import { errorText } from "../../values";

const PI_THINKING_LEVELS: readonly ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];
// Offered only when the model's `thinkingLevelMap` names them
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
  private piProcess: PiProcess | null = null;

  constructor(private readonly settings: ServiceSettings) {}

  /** Rejects `unavailable` when Pi cannot be asked; a failed attempt is not kept. */
  list(): Promise<Model[]> {
    this.models ??= this.askPi().catch((error: unknown) => {
      this.models = null;
      throw new EngineError("unavailable", `Pi's models cannot be listed: ${errorText(error)}`);
    });
    return this.models;
  }

  /** Rejects `invalid_input` for a model Pi does not offer. */
  async find(id: ModelId): Promise<Model> {
    const model = (await this.list()).find((candidate) => candidate.id === id);
    if (model === undefined) throw new EngineError("invalid_input", `Pi offers no model ${id}`);
    return model;
  }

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

/** Rejects `invalid_input` for a thinking level `model` lacks. */
export function requireThinkingLevel(model: Model, thinking: ThinkingLevel): void {
  if (model.thinkingLevels.includes(thinking)) return;
  throw new EngineError("invalid_input", `Model ${model.id} has no thinking level ${thinking}`);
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
