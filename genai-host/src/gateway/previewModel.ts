/**
 * The preview model pin (contract preview-model-pin): `GIGACHAD_PREVIEW_MODEL` names the cheap model a preview's model
 * calls run on, apart from the models somebody picked in a model menu of that preview.
 *
 * - Consumes: the environment at start; the completion bridge (`completionBridge.ts`) to check models against
 * - Provides: `readPreviewModel` (the check), `PREVIEW_MODEL` (read once at module load), `createPreviewPin` and
 *   `PREVIEW_PIN`, used by the gateway (`index.ts`) and the engine bridge (`../engine/index.ts`)
 *
 * Invariants:
 * - Unset or empty: `undefined`, the bridge is asked nothing (so no Pi runtime is created) and nothing changes
 * - Set: `<provider>/<model id>` the bridge serves, else loading this module rejects with the value named,
 *   so genai-host fails at start instead of falling back; a catalogue that cannot be read rejects with its own error
 * - The model a request, a role or a stored chat names is no pick: a preview holds a copy of the owner's data, which names
 *   expensive models nobody chose there. Only `pick` adds one, and it then holds for the whole preview
 */
import type { CompletionBridge } from "completion-bridge";
import { join } from "node:path";
import { jsonFileRecord } from "../json.ts";
import { completionBridge } from "./completionBridge.ts";

export const PREVIEW_MODEL_VARIABLE = "GIGACHAD_PREVIEW_MODEL";

/** The pinned `<provider>/<model id>` from `environment`, undefined when unset or empty; throws for a model `bridge` does not serve. */
export async function readPreviewModel(
  environment: Record<string, string | undefined>,
  bridge: Pick<CompletionBridge, "serves">,
): Promise<string | undefined> {
  const value = environment[PREVIEW_MODEL_VARIABLE];
  if (!value) return undefined;
  const hasProvider = value.indexOf("/") > 0;
  if (!hasProvider || !(await bridge.serves(value))) {
    throw new Error(`${PREVIEW_MODEL_VARIABLE}=${value} names no <provider>/<model id> Pi knows`);
  }
  return value;
}

/** What a preview's model calls run on: `model`, and the `picked` ones where they are asked for. */
export type PreviewModels = { model: string; picked: string[] };

export type PreviewPin = {
  models(): Promise<PreviewModels>;
  /** The model a call asking for `requested` runs on. */
  runs(requested: unknown): Promise<string>;
  /** Let calls that ask for `model` run on it from now on. */
  pick(model: string): Promise<PreviewModels>;
};

/** A pin to `model` whose picks are kept in the JSON file `path`, in memory without one. */
export function createPreviewPin(model: string, path?: string): PreviewPin {
  const picked = jsonFileRecord<Set<string>>(path, {
    empty: () => new Set(),
    fromJson(json, file) {
      if (!Array.isArray(json) || !json.every((entry) => typeof entry === "string")) throw new Error(`${file} is no list of models`);
      return new Set(json as string[]);
    },
    toJson: (models) => [...models],
  });
  const models = async () => ({ model, picked: [...(await picked.value())] });
  return {
    models,
    runs: async (requested) => (typeof requested === "string" && (await picked.value()).has(requested) ? requested : model),
    async pick(choice) {
      await picked.change((current) => void current.add(choice));
      return models();
    },
  };
}

/** This genai-host's pinned model, undefined when not pinned. */
export const PREVIEW_MODEL: string | undefined = await readPreviewModel(process.env, completionBridge);

const stateDirectory = process.env.GIGACHAD_TOOLS_STATE_DIR;

/** This genai-host's pin, undefined when not pinned. */
export const PREVIEW_PIN: PreviewPin | undefined =
  PREVIEW_MODEL === undefined ? undefined : createPreviewPin(PREVIEW_MODEL, stateDirectory ? join(stateDirectory, "picked-models.json") : undefined);
