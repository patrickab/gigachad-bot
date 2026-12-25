// Operation group of the model switch: `setModel`, a session's model and thinking level (capability `modelSwitch`).
// - Recorded as Pi records it (contract `pi-facts`): a `model_change` entry for a model (written every time, as Pi's
//   `set_model` does), then a `thinking_level_change` for a level that differs from the current one
// - A model alone through a running Pi takes the level Pi's `set_model` gives it (the agent dir's settings for that
//   model, else their `defaultThinkingLevel`, else the current level), which Pi records; a passed level is set after
//   the switch, so it holds. Without a process a model alone keeps the recorded level
// - Made through whoever may write the session file (`recordedChange.ts`): `set_model` and `set_thinking_level` on a
//   running Pi, else the entries themselves
// - Checked before anything changes: an empty input, a model Pi does not offer and a level the target model does not
//   list reject `invalid_input`; an unknown session `not_found`
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `MODEL_SWITCH_METHODS`. Builds on
// `sessions.ts` (the session on disk) and `models.ts` (Pi's models).
import { EngineError, type Model, type ModelId, type SessionId, type SessionSummary, type ThinkingLevel } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import type { LiveSession } from "./liveSession";
import type { ModelList } from "./models";
import { applyRecordedChange, type RecordedChange } from "./recordedChange";
import type { OperationGroup } from "./sessionMethods";

/** The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`. */
export const MODEL_SWITCH_METHODS = {
  setModel: "sessions.setModel",
} as const;

type SetModelInput = { id: SessionId; model?: ModelId; thinking?: ThinkingLevel };

/** What changes: the model to record, if any, and the level to record when it differs from the current one. */
type ModelChange = { model?: Model; thinking?: ThinkingLevel };

const modelSwitch: OperationGroup = {
  capabilities: ["modelSwitch"],
  methods: [MODEL_SWITCH_METHODS.setModel],
  register: ({ service, sessions, models }) => {
    service.registerMethod(MODEL_SWITCH_METHODS.setModel, async (input: SetModelInput): Promise<SessionSummary> => {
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

/** A passed level is set after `set_model`, which may have moved it; Pi records the level only when it changes. */
async function applyThroughPi(live: LiveSession, change: ModelChange): Promise<void> {
  if (change.model !== undefined) await live.request({ type: "set_model", ...providerAndModelId(change.model.id) });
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
