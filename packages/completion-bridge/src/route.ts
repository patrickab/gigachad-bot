// Chooses the adapter of each completion: Anthropic models go to OMP when it is there, everything else to Pi.
// - By id only: a present OMP that fails a call is not replaced by Pi, its error reaches the caller.
// - Catalogue and quota are always Pi's; OMP serves the same `anthropic/<id>` ids.
import type { Completer, CompletionBridge } from "./contract";

const OMP_MODEL_PREFIX = "anthropic/";

/** `model` comes from an unvalidated request body, so it may be missing or no string. */
function isOmpModel(model: unknown): boolean {
  return typeof model === "string" && model.startsWith(OMP_MODEL_PREFIX);
}

/** One bridge over Pi and, when present, OMP. */
export function routeCompletions({ pi, omp }: { pi: CompletionBridge; omp?: Completer }): CompletionBridge {
  return {
    async complete(request, signal) {
      const completer = omp && isOmpModel(request.model) ? omp : pi;
      return completer.complete(request, signal);
    },
    models: () => pi.models(),
    serves: (model) => pi.serves(model),
    usage: (options) => pi.usage(options),
    redeemUsageReset: (redemption) => pi.redeemUsageReset(redemption),
    close() {
      omp?.close();
      pi.close();
    },
  };
}
