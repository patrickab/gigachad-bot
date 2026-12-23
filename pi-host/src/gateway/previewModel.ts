/**
 * The preview model pin (contract preview-model-pin): `GIGACHAD_PREVIEW_MODEL` names the one model every model call
 * of this pi-host runs on, so a review preview stays on the cheapest model without changing the shared Pi engine's setup.
 *
 * - Consumes: the environment at start; a pi-ai `Models` collection (Pi's runtime) to check the value against
 * - Provides: `readPreviewModel` (the check), `PREVIEW_MODEL` (read once at module load), used by the gateway
 *   (`index.ts`) and the engine bridge (`../engine/index.ts`)
 *
 * Invariants:
 * - Unset or empty: `undefined`, no Pi runtime is created and nothing changes
 * - Set: `<provider>/<model id>` the gateway would serve, else loading this module rejects with the value named,
 *   so pi-host fails at start instead of falling back
 */
import type { Models } from "@earendil-works/pi-ai";
import { resolveModel } from "./models.ts";
import { HttpError } from "./openai.ts";
import { reloadingPiRuntime } from "./runtime.ts";

export const PREVIEW_MODEL_VARIABLE = "GIGACHAD_PREVIEW_MODEL";

/** The pinned `<provider>/<model id>` from `environment`, undefined when unset or empty; throws for a model Pi lacks. */
export async function readPreviewModel(
  environment: Record<string, string | undefined>,
  models: () => Promise<Models>,
): Promise<string | undefined> {
  const value = environment[PREVIEW_MODEL_VARIABLE];
  if (!value) return undefined;
  const unknown = new Error(`${PREVIEW_MODEL_VARIABLE}=${value} names no <provider>/<model id> Pi knows`);
  if (value.indexOf("/") <= 0) throw unknown;
  const available = await models();
  try {
    await resolveModel(available, value);
  } catch (error) {
    if (error instanceof HttpError) throw unknown;
    throw error;
  }
  return value;
}

/** This pi-host's pinned model, undefined when not pinned. */
export const PREVIEW_MODEL: string | undefined = await readPreviewModel(process.env, reloadingPiRuntime());
