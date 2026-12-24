/**
 * This genai-host's one `CompletionBridge`: the only place that chooses completion-bridge's adapters.
 *
 * - Consumes: `completion-bridge` and its `/pi` and `/omp` entries (contract completion-bridge), the addresses of
 *   OMP's broker and gateway in `deploy/addresses.json`
 * - Provides: `completionBridge`, shared by the routes (`index.ts`), the preview model pin (`previewModel.ts`) and
 *   `server.ts`, which closes it at shutdown
 *
 * Loading this module starts nothing: Pi's runtime and OMP's services start with the first call that needs them.
 */
import { type CompletionBridge, routeCompletions } from "completion-bridge";
import { createOmpBridge } from "completion-bridge/omp";
import { createPiBridge } from "completion-bridge/pi";
import addresses from "../../../deploy/addresses.json";

const { ompBroker, ompGateway } = addresses.shared;
const ompAddresses = {
  broker: `${ompBroker.host}:${ompBroker.port}`,
  gateway: `${ompGateway.host}:${ompGateway.port}`,
};

/** Pi's models and quota; Anthropic completions through OMP when it is installed, every other one through Pi. */
export const completionBridge: CompletionBridge = routeCompletions({
  pi: createPiBridge(),
  omp: createOmpBridge({ addresses: ompAddresses }),
});
