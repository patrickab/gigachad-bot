// Operation group of `usage`, a harness's usage meters (capability `usage`).
// - `pi-bare` has no meters, so `usage("pi-bare")` answers `[]`: Pi 1.11 exposes no subscription usage (no RPC
//   command, extension API or file) and the t3 fork has no limits for its Pi provider either (`src/t3/usage.ts`)
// - Any other harness fails `not_found`; no credential is read and no provider is called
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `USAGE_METER_METHODS`.
import { EngineError, type HarnessId, type UsageMeter } from "harness-bridge";

import { PI_BARE_HARNESS } from "../definition";
import type { OperationGroup } from "./sessionMethods";

/** The service method of the `Engine` operation of the same name. */
export const USAGE_METER_METHODS = {
  usage: "pi.usage",
} as const;

export type UsageInput = { harness: HarnessId };

const usageMeters: OperationGroup = {
  capabilities: ["usage"],
  methods: Object.values(USAGE_METER_METHODS),
  register: ({ service }) => {
    service.registerMethod(USAGE_METER_METHODS.usage, (input: UsageInput): UsageMeter[] => {
      if (input.harness !== PI_BARE_HARNESS) {
        throw new EngineError("not_found", `The Pi engine lists no harness ${input.harness}`);
      }
      return [];
    });
  },
};

export default usageMeters;
