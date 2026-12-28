/**
 * The preview model pin: `GIGACHAD_PREVIEW_MODEL` names the cheap model a preview's model calls run on, apart from
 * models picked in a model menu of that preview.
 */
import type { CompletionBridge } from "completion-bridge";
import { join } from "node:path";
import { jsonFileRecord } from "../json.ts";
import { completionBridge } from "./completionBridge.ts";

export const PREVIEW_MODEL_VARIABLE = "GIGACHAD_PREVIEW_MODEL";

/** The pinned `<provider>/<model id>`, undefined when unset or empty; throws for a model `bridge` does not serve. */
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
  /** Lets calls that ask for `model` run on it from now on. */
  pick(model: string): Promise<PreviewModels>;
};

/** A pin to `model` whose picks are kept in the JSON file `path`, in memory without one. */
export function createPreviewPin(model: string, path?: string): PreviewPin {
  // Only `pick` adds one: a preview's copy of the owner's data names expensive models nobody chose there.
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

// Read at load, so that a wrong model fails the start.
export const PREVIEW_MODEL: string | undefined = await readPreviewModel(process.env, completionBridge);

const stateDirectory = process.env.GIGACHAD_TOOLS_STATE_DIR;

export const PREVIEW_PIN: PreviewPin | undefined =
  PREVIEW_MODEL === undefined ? undefined : createPreviewPin(PREVIEW_MODEL, stateDirectory ? join(stateDirectory, "picked-models.json") : undefined);
