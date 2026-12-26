// completion-bridge/pi: completions, the model list and the quota over Pi's own runtime and logins.
// - Provides `createPiBridge`, the `CompletionBridge` over pi-ai; the only entry that imports the Pi SDK.
// - Provides `renewLogin`, which renews a login of Pi before Pi itself would, and `startClaudeLogin`/`finishClaudeLogin`,
//   which sign in to a further Claude subscription.
// - Creating the bridge does nothing yet: Pi's runtime starts with the first call that needs it.
import type { Models } from "@earendil-works/pi-ai";
import type { CompletionBridge } from "../contract";
import { runCompletion } from "./completions";
import { findServedModel, listedModels } from "./models";
import { reloadingPiRuntime } from "./runtime";
export { ClaudeLoginRefused, finishClaudeLogin, startClaudeLogin } from "./login";
export { renewLogin } from "./runtime";
import { createUsage, type FetchJson } from "./usage";

/** The bridge over Pi's runtime; both options are test seams (pi-ai's faux provider, a fake quota endpoint). */
export function createPiBridge(options: { models?: () => Promise<Models>; fetchJson?: FetchJson } = {}): CompletionBridge {
  const models = options.models ?? reloadingPiRuntime();
  const usage = createUsage(models, options.fetchJson);
  return {
    complete: async (request, signal) => runCompletion(await models(), request, signal),
    models: async () => listedModels(await models()),
    serves: async (model) => (await findServedModel(await models(), model)) !== undefined,
    usage: async ({ refresh = false } = {}) => usage(refresh),
    close() {}, // Pi's runtime runs in this process and holds nothing to end.
  };
}
