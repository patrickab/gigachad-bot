// A t3 session's harness commands: listing them and running one (`commands`, `runCommand`, capability `commands`).
// - The list comes from the fork's `GET /api/gigachad/threads/<threadId>/commands`; the fork launches a short-lived
//   harness process for it and answers 501 for harnesses without a command list (all but Pi)
// - Every operation reads the session's thread first: an unknown session rejects `not_found`, a harness that does not
//   declare `commands` rejects `unsupported` before any command request reaches the fork
// - On the fork every command is a run: `runCommand` sends `/<name> <args>` as a message through `turnControl.ts` and
//   answers that run's turn, never `null`, also for a command the harness handles without a turn (the run then
//   completes without an assistant message); a run in progress makes it reject `conflict` as `send` does
// - A name the session's harness does not list rejects `not_found`; this costs one listing per `runCommand`
// - Declares its capabilities in `CAPABILITIES` and, per bare harness, those not proven in
//   `UNPROVEN_CAPABILITIES_BY_HARNESS`; `engine.ts` assembles the engine's and each harness's set from them
// Works with `engine.ts` (delegates here), `turnControl.ts` (starting the command's turn), `wire.ts`.
import { EngineError, type Capability, type HarnessCommand, type SessionId, type TurnId } from "harness-bridge";

import { translatingWireErrors, unsupported } from "./errors";
import { requireSessionCapability, send, type HarnessCapabilities, type UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["commands"]);
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {
  "claude-bare": ["commands"],
  "codex-bare": ["commands"],
};

const HTTP_BAD_REQUEST = 400;
const HTTP_NOT_FOUND = 404;
const HTTP_NOT_IMPLEMENTED = 501;

/** `GET /api/gigachad/threads/<threadId>/commands`, as far as this module reads it. */
type T3ThreadCommands = { commands: { name: string; description: string | null; source: HarnessCommand["source"] }[] };

export async function commands(wire: Wire, capabilitiesOf: HarnessCapabilities, id: SessionId): Promise<HarnessCommand[]> {
  await requireSessionCapability(wire, capabilitiesOf, id, "commands");
  return listedCommands(wire, id);
}

export async function runCommand(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  input: { name: string; args?: string },
): Promise<TurnId> {
  await requireSessionCapability(wire, capabilitiesOf, id, "commands");
  const isListed = (await listedCommands(wire, id)).some((command) => command.name === input.name);
  if (!isListed) throw new EngineError("not_found", `Session ${id} offers no command "${input.name}"`);

  const text = input.args === undefined ? `/${input.name}` : `/${input.name} ${input.args}`;
  return send(wire, id, { message: [{ type: "text", text }] }, capabilitiesOf);
}

async function listedCommands(wire: Wire, id: SessionId): Promise<HarnessCommand[]> {
  const path = `/api/gigachad/threads/${encodeURIComponent(id)}/commands`;
  const response = await translatingWireErrors(wire.http(path));
  if (response.status === HTTP_NOT_FOUND) throw new EngineError("not_found", `Unknown session ${id}`);
  if (response.status === HTTP_NOT_IMPLEMENTED) throw unsupported("commands", `the harness of session ${id} lists no commands`);
  if (response.status === HTTP_BAD_REQUEST) {
    throw new EngineError("invalid_input", `The fork refused listing the commands of ${id}: ${await response.text()}`);
  }
  if (!response.ok) throw new EngineError("unavailable", `Listing the commands of ${id} answered ${response.status}`);
  const body = (await response.json()) as T3ThreadCommands;
  return body.commands.map(({ name, description, source }) => ({ name, description, source }));
}
