// completion-bridge/pi: completions, the model list and the quota over Pi's own runtime and logins.
// - Provides `createPiBridge`, the `CompletionBridge` over pi-ai; the only entry that imports the Pi SDK.
// - Provides `renewLogin`, which renews a login of Pi before Pi itself would.
// - Creating the bridge does nothing yet: Pi's runtime starts with the first call that needs it.
import type { Models } from "@earendil-works/pi-ai";
import type { ClaudeCredits, CompletionBridge } from "../contract";
import { runCompletion } from "./completions";
import { createRelief } from "./relief";
import { findServedModel, listedModels } from "./models";
import { reloadingPiRuntime } from "./runtime";
export { renewLogin } from "./runtime";
import { createUsage, type FetchJson, type PostJson } from "./usage";

/** The bridge over Pi's runtime. `claudeCredits`: without it no API key is used; the other options are test seams. */
export function createPiBridge(
  options: { claudeCredits?: ClaudeCredits; models?: () => Promise<Models>; fetchJson?: FetchJson; postJson?: PostJson } = {},
): CompletionBridge {
  const models = options.models ?? reloadingPiRuntime();
  const usage = createUsage(models, options.fetchJson, options.postJson);
  const relief = createRelief(usage.readMistral, options.claudeCredits);
  return {
    complete: async (request, signal) => runCompletion(await models(), request, signal, relief),
    models: async () => listedModels(await models()),
    serves: async (model) => (await findServedModel(await models(), model)) !== undefined,
    usage: async ({ refresh = false } = {}) => usage.read(refresh),
    redeemUsageReset: (redemption) => usage.redeem(redemption),
    relieve: relief.relieve,
    hasCredit: relief.hasCredit,
    spent: relief.spent,
    close() {}, // Pi's runtime runs in this process and holds nothing to end.
  };
}
