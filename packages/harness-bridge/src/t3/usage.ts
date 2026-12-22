// The subscription meters of the logins a t3 harness uses (`usage`, capability `usage`).
// - Reads `usageLimits.windows` of the harness's provider instance in `server.getConfig`: `label` as is,
//   `usedPercent` (0-100) as `usedFraction` (0-1), `resetsAt` or `null`; no `usageLimits` answers `[]`
// - The fork probes limits in the background, so a freshly started server may answer `[]` until its first probe ends
// - A harness `harnesses()` does not list (unknown, disabled or not installed) fails `not_found`, checked before the
//   capability so an unknown harness is never reported `unsupported`
// - Declares its capabilities in `CAPABILITIES` and, per bare harness, those not proven in
//   `UNPROVEN_CAPABILITIES_BY_HARNESS`; `engine.ts` assembles the engine's and each harness's set from them
// Works with `engine.ts` (delegates here), `wireTypes.ts` (provider instance shape).
import { EngineError, type Capability, type HarnessId, type UsageMeter } from "harness-bridge";

import { translatingWireErrors, unsupported } from "./errors";
import type { HarnessCapabilities, UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";
import type { T3Provider } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["usage"]);
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {};

/** One limit window of a provider instance, as `server.getConfig` encodes it. */
type T3UsageWindow = { label: string; usedPercent: number; resetsAt?: string };
type T3ProviderWithLimits = T3Provider & { usageLimits?: { windows: T3UsageWindow[] } };

const PERCENT = 100;

export async function usage(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  harness: HarnessId,
): Promise<UsageMeter[]> {
  const config = await translatingWireErrors(
    wire.call<{ providers: T3ProviderWithLimits[] }>("server.getConfig", {}),
  );
  const provider = config.providers.find(
    (candidate) => candidate.instanceId === harness && candidate.enabled && candidate.installed,
  );
  if (provider === undefined) throw new EngineError("not_found", `The t3 engine lists no harness ${harness}`);
  if (!capabilitiesOf(harness).has("usage")) throw unsupported("usage");
  const windows = provider.usageLimits?.windows ?? [];
  return windows.map(toUsageMeter);
}

function toUsageMeter(window: T3UsageWindow): UsageMeter {
  return { label: window.label, usedFraction: window.usedPercent / PERCENT, resetsAt: window.resetsAt ?? null };
}
