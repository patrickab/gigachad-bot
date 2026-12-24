/**
 * The preview model pin (contract preview-model-pin): `GIGACHAD_PREVIEW_MODEL` names the one model every model call
 * of this genai-host runs on, so a review preview stays on the cheapest model without changing the shared Pi engine's setup.
 *
 * - Consumes: the environment at start; the completion bridge (`completionBridge.ts`) to check the value against
 * - Provides: `readPreviewModel` (the check), `PREVIEW_MODEL` (read once at module load), used by the gateway
 *   (`index.ts`) and the engine bridge (`../engine/index.ts`)
 *
 * Invariants:
 * - Unset or empty: `undefined`, the bridge is asked nothing (so no Pi runtime is created) and nothing changes
 * - Set: `<provider>/<model id>` the bridge serves, else loading this module rejects with the value named,
 *   so genai-host fails at start instead of falling back; a catalogue that cannot be read rejects with its own error
 */
import type { CompletionBridge } from "completion-bridge";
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

/** This genai-host's pinned model, undefined when not pinned. */
export const PREVIEW_MODEL: string | undefined = await readPreviewModel(process.env, completionBridge);
