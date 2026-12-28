// The entry `completion-bridge/pi`: the bridge over Pi's runtime and logins, and the renewal of a login before Pi would.
import type { Models } from "@earendil-works/pi-ai";
import type { ClaudeCredits, CompletionBridge } from "../contract";
import { runCompletion } from "./completions";
import { createRelief } from "./relief";
import { findServedModel, listedModels } from "./models";
import { reloadingPiRuntime } from "./runtime";
export { renewLogin } from "./runtime";
import { createUsage, type FetchJson, type PostJson } from "./usage";

/** Pi's runtime starts with the first call that needs it. Without `claudeCredits` no API key is used; the other options are test seams. */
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
    close() {},
  };
}
