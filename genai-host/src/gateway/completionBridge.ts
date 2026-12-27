/**
 * This genai-host's one `CompletionBridge`: the only place that chooses completion-bridge's adapters.
 *
 * - Consumes: `completion-bridge/pi` (contract completion-bridge)
 * - Provides: `completionBridge`, shared by the routes (`index.ts`), the preview model pin (`previewModel.ts`) and
 *   `server.ts`, which closes it at shutdown
 *
 * Loading this module starts nothing: Pi's runtime starts with the first call that needs it.
 */
import type { CompletionBridge } from "completion-bridge";
import { createPiBridge } from "completion-bridge/pi";

/** Everything runs on Pi, so a completion is billed to the account Pi is switched to (OMP would keep its own). */
export const completionBridge: CompletionBridge = createPiBridge();
