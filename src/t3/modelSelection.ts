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
import { thinkingLevelOf, toHarness, toSessionSummary } from "./mapping";
import { projectionOf, requireSessionCapability, type HarnessCapabilities, UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";
import type { T3ModelSelection, T3Provider } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["modelSwitch"]);
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {};

/** The model selection option holding the thinking level, as `mapping.ts` reads it. */
const THINKING_OPTION_ID = "thinking";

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

  const targetModel = await modelOf(wire, capabilitiesOf, harness, input.model ?? (thread.modelSelection.model as ModelId));
  const thinking = thinkingLevelFor(targetModel, input.thinking, thinkingLevelOf(thread.modelSelection));
  const modelSelection = withModelAndThinking(thread.modelSelection, targetModel.id, thinking);
  await translatingWireErrors(
    wire.call("orchestration.dispatchCommand", {
      type: "thread.model-selection.set",
      commandId: crypto.randomUUID(),
      threadId: id,
      modelSelection,
    }),
  );
  return toSessionSummary(await projectionOf(wire, id));
}

/** The harness's model `model`; rejects `invalid_input` when the harness does not list it. */
async function modelOf(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  harness: HarnessId,
  model: ModelId,
): Promise<Model> {
  const config = await translatingWireErrors(wire.call<{ providers: T3Provider[] }>("server.getConfig", {}));
  const provider = config.providers.find((candidate) => candidate.instanceId === harness);
  const listedModel = provider && toHarness(provider, capabilitiesOf(harness)).models.find((candidate) => candidate.id === model);
  if (listedModel === undefined) {
    throw new EngineError("invalid_input", `Harness ${harness} lists no model ${model}`);
  }
  return listedModel;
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
  model: ModelId,
  thinking: ThinkingLevel | null,
): T3ModelSelection {
  const otherOptions = (selection.options ?? []).filter((option) => option.id !== THINKING_OPTION_ID);
  const thinkingOptions = thinking === null ? [] : [{ id: THINKING_OPTION_ID, value: thinking }];
  return { instanceId: selection.instanceId, model, options: [...otherOptions, ...thinkingOptions] };
}
