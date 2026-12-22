// Deleting a t3 session (`deleteSession`, capability `delete`): the fork's harness-neutral `thread.delete`.
// - Reads the thread first: an unknown or deleted thread rejects `not_found` there (the fork itself accepts a
//   `thread.delete` of an already deleted thread), and its harness must declare `delete`
// - Interrupts a running turn before deleting, so its `turn.ended` (interrupted) precedes `session.deleted`; the fork
//   would otherwise cancel the run only after its `thread.deleted`, past the end of a session scope's events
// - The fork keeps the workspace and the native session files; the thread, its runs and checkpoints read as gone
// - Declares its capabilities in `CAPABILITIES` and, per bare harness, those not proven in
//   `UNPROVEN_CAPABILITIES_BY_HARNESS`; `engine.ts` assembles the engine's and each harness's set from them
// Works with `engine.ts` (delegates here), `turnControl.ts` (interrupt) and `events.ts` (`session.deleted`).
import type { Capability, SessionId } from "harness-bridge";

import { translatingWireErrors } from "./errors";
import { interrupt, requireSessionCapability, type HarnessCapabilities, type UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["delete"]);
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {};

export async function deleteSession(wire: Wire, capabilitiesOf: HarnessCapabilities, id: SessionId): Promise<void> {
  await requireSessionCapability(wire, capabilitiesOf, id, "delete");
  await interrupt(wire, id);
  const command = { type: "thread.delete", commandId: crypto.randomUUID(), threadId: id };
  await translatingWireErrors(wire.call("orchestration.dispatchCommand", command));
}
