// Changing a t3 session's model and thinking level (`setModel`, capability `modelSwitch`) on the fork's
// `thread.model-selection.set`.
// - Order: the thread is read first (unknown session -> `not_found`), the harness's capability is checked next, the
//   input is validated against the harness's models from `server.getConfig` last; nothing is sent before all passed
// - The fork accepts the command while a run is active and applies it from the next run's start; the transcript is
//   kept. `events.ts` announces the change as `session.updated` from the fork's `thread.model-selection-updated`
// - A level is valid only when the target model lists it (`mapping.ts` reads the levels from the fork's `thinking`
//   option); a model change without a level keeps the current level where the new model lists it, else drops it
// - Options other than `thinking` (written by the fork or other clients) are kept as they are
// - Declares its capabilities in `CAPABILITIES` and, per bare harness, those not proven in
//   `UNPROVEN_CAPABILITIES_BY_HARNESS`; `engine.ts` assembles the engine's and each harness's set from them
// Works with `engine.ts` (delegates here), `mapping.ts` (summaries, models, the thinking option) and `wire.ts`.
import {
  EngineError,
  type Capability,
  type HarnessId,
  type Model,
  type ModelId,
  type SessionId,
  type SessionSummary,
  type ThinkingLevel,
} from "harness-bridge";

import { translatingWireErrors } from "./errors";
import { isReasoningOptionId, projectionSummary, reasoningOptionOf, thinkingLevelOf, toModel } from "./mapping";
import { projectionOf, requireSessionCapability, type HarnessCapabilities, UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";
import type { T3ModelSelection, T3Provider, T3ProviderModel } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["modelSwitch"]);
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {};

type ModelChange = { model?: ModelId; thinking?: ThinkingLevel };

export async function setModel(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  input: ModelChange,
): Promise<SessionSummary> {
  const thread = await requireSessionCapability(wire, capabilitiesOf, id, "modelSwitch");
  const harness = thread.providerInstanceId as HarnessId;
  if (input.model === undefined && input.thinking === undefined) {
    throw new EngineError("invalid_input", "setModel needs a model, a thinking level or both");
  }

  const { wireModel } = await listedModelOf(wire, harness, input.model ?? (thread.modelSelection.model as ModelId));
  const targetModel = toModel(wireModel);
  const thinking = thinkingLevelFor(targetModel, input.thinking, thinkingLevelOf(thread.modelSelection));
  const modelSelection = withModelAndThinking(thread.modelSelection, wireModel, thinking);
  await translatingWireErrors(
    wire.call("orchestration.dispatchCommand", {
      type: "thread.model-selection.set",
      commandId: crypto.randomUUID(),
      threadId: id,
      modelSelection,
    }),
  );
  return projectionSummary(await projectionOf(wire, id));
}

/** The harness's model `model` as the fork lists it; rejects `invalid_input` when the harness does not list it. */
export async function listedModelOf(
  wire: Wire,
  harness: HarnessId,
  model: ModelId,
): Promise<{ wireModel: T3ProviderModel }> {
  const config = await translatingWireErrors(wire.call<{ providers: T3Provider[] }>("server.getConfig", {}));
  const provider = config.providers.find((candidate) => candidate.instanceId === harness);
  const wireModel = provider?.models.find((candidate) => candidate.slug === model);
  if (wireModel === undefined) throw new EngineError("invalid_input", `Harness ${harness} lists no model ${model}`);
  return { wireModel };
}

/**
 * The selection options that run `model` at `thinking`, under the model's own reasoning option id. The option ids
 * differ per agent, so any reasoning option of the previous model is dropped first.
 */
export function thinkingOptionsFor(
  model: T3ProviderModel,
  thinking: ThinkingLevel | null,
): { id: string; value: string }[] {
  if (thinking === null) return [];
  const optionId = reasoningOptionOf(model)?.id;
  if (optionId === undefined) {
    throw new EngineError("invalid_input", `Model ${model.slug} lists no thinking level ${thinking}`);
  }
  return [{ id: optionId, value: thinking }];
}

/**
 * The level the next turn runs with: the requested one, which `model` must list, else the current one where `model`
 * lists it; `null` for none.
 */
function thinkingLevelFor(
  model: Model,
  requested: ThinkingLevel | undefined,
  current: ThinkingLevel | null,
): ThinkingLevel | null {
  if (requested !== undefined) {
    if (!model.thinkingLevels.includes(requested)) {
      throw new EngineError("invalid_input", `Model ${model.id} lists no thinking level ${requested}`);
    }
    return requested;
  }
  return current !== null && model.thinkingLevels.includes(current) ? current : null;
}

function withModelAndThinking(
  selection: T3ModelSelection,
  model: T3ProviderModel,
  thinking: ThinkingLevel | null,
): T3ModelSelection {
  const otherOptions = (selection.options ?? []).filter((option) => !isReasoningOptionId(option.id));
  return {
    instanceId: selection.instanceId,
    model: model.slug,
    options: [...otherOptions, ...thinkingOptionsFor(model, thinking)],
  };
}
