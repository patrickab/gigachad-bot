// Sets a session's model and thinking level, through its running Pi process or else in its file. Rejects `invalid_input`
// for a model Pi does not offer or a level the model lacks. A running Pi gives a model set without a level its own.
import { EngineError, type Model, type ModelId, type ThinkingLevel } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import { MODEL_SWITCH_METHODS, OPERATIONS, type SetModelInput } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import type { ModelList } from "./models";
import { applyRecordedChange, type RecordedChange } from "./recordedChange";
import type { OperationGroup } from "./sessionMethods";

type ModelChange = { model?: Model; thinking?: ThinkingLevel };

const modelSwitch: OperationGroup = {
  ...OPERATIONS.modelSwitch,
  register: ({ service, sessions, models }) => {
    service.registerMethod(MODEL_SWITCH_METHODS.setModel, async (input) => {
      const session = await sessions.sessionOnDisk(input.id);
      const change = await validatedChange(session, input, models);
      return applyRecordedChange({ service, sessions }, session, {
        throughPi: (live) => applyThroughPi(live, change),
        entries: entriesOf(session, change),
      });
    });
  },
};

export default modelSwitch;

async function validatedChange(session: CatalogueEntry, input: SetModelInput, models: ModelList): Promise<ModelChange> {
  if (input.model === undefined && input.thinking === undefined) {
    throw new EngineError("invalid_input", "setModel needs a model, a thinking level or both");
  }
  const model = input.model === undefined ? undefined : await models.find(input.model);
  if (input.thinking === undefined) return { model };
  const targetModel = model ?? (await currentModel(session, models));
  if (!targetModel.thinkingLevels.includes(input.thinking)) {
    throw new EngineError("invalid_input", `Model ${targetModel.id} has no thinking level ${input.thinking}`);
  }
  return { model, thinking: input.thinking };
}

async function currentModel(session: CatalogueEntry, models: ModelList): Promise<Model> {
  if (session.model === null) {
    throw new EngineError("invalid_input", `Session ${session.id} records no model to set a thinking level for`);
  }
  return models.find(session.model);
}

async function applyThroughPi(live: LiveSession, change: ModelChange): Promise<void> {
  if (change.model !== undefined) await live.request({ type: "set_model", ...providerAndModelId(change.model.id) });
  // Set after the model, since `set_model` may move the level
  if (change.thinking !== undefined) await live.request({ type: "set_thinking_level", level: change.thinking });
}

function entriesOf(session: CatalogueEntry, change: ModelChange): RecordedChange["entries"] {
  const model = change.model === undefined ? [] : [{ type: "model_change", ...providerAndModelId(change.model.id) }];
  const thinking = isThinkingChanged(change, session.thinking)
    ? [{ type: "thinking_level_change", thinkingLevel: change.thinking }]
    : [];
  return [...model, ...thinking];
}

function isThinkingChanged(change: ModelChange, currentThinking: ThinkingLevel | null): change is { thinking: ThinkingLevel } {
  return change.thinking !== undefined && change.thinking !== currentThinking;
}

function providerAndModelId(model: ModelId): { provider: string; modelId: string } {
  const separatorIndex = model.indexOf("/");
  return { provider: model.slice(0, separatorIndex), modelId: model.slice(separatorIndex + 1) };
}
