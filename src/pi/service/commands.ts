// Operation group of commands: the session's harness commands (Pi's extension commands, prompt templates and
// skills) and running one (capability `commands`).
// - The list is Pi's `get_commands` of the session's Pi process, without the engine's own commands
//   (`ENGINE_COMMANDS` of `piExtension.ts`), so none of them is ever listed or runnable
// - Both operations start the session's Pi process when none runs through `Sessions.writeThroughPi`, as a turn does
//   (a starting Pi may append to the file: a thinking level the file lacks), so both are refused `conflict` /
//   `open_elsewhere` while a Pi outside the service holds the session; while one runs they ask it directly, so
//   listing never waits for a running turn
// - A name the list does not hold rejects `not_found`; this costs one listing per `runCommand`
// - A prompt template or skill expands into a user message: it runs as a turn of its own (`Sessions.send`, behind a
//   turn marker), answers that turn and rejects `conflict` / `running` while a turn runs
// - An extension command runs at once, also while a turn runs, and answers `null`. Limit: a command whose handler
//   starts a run of its own (`sendMessage` with `triggerTurn`) runs it without a turn the service tracks
// - Outside a running turn an extension command runs through `Sessions.writeThroughPi`, since its handler may write
//   the session file; inside one the running turn holds the lock for that same Pi process
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `COMMAND_METHODS`; builds on `sessions.ts`.
import { EngineError, type HarnessCommand, type SessionId, type TurnId } from "harness-bridge";

import { ENGINE_COMMANDS } from "../piExtension";
import type { LiveSession } from "./liveSession";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

/** The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`. */
export const COMMAND_METHODS = {
  commands: "commands.list",
  runCommand: "commands.run",
} as const;

type RunCommandInput = { id: SessionId; name: string; args?: string };

/** Pi's `get_commands` answer, as far as this module reads it. */
type PiCommands = { commands: { name: string; description?: string; source: HarnessCommand["source"] }[] };

const commands: OperationGroup = {
  capabilities: ["commands"],
  methods: Object.values(COMMAND_METHODS),
  register: ({ service, sessions }) => {
    service.registerMethod(COMMAND_METHODS.commands, (input: { id: SessionId }) => listCommands(sessions, input.id));
    service.registerMethod(COMMAND_METHODS.runCommand, (input: RunCommandInput) => runCommand(sessions, input));
  },
};

export default commands;

async function listCommands(sessions: Sessions, id: SessionId): Promise<HarnessCommand[]> {
  const live = sessions.liveSessionOf(id) ?? (await sessions.writeThroughPi(id, async (started) => started));
  const { commands: piCommands } = await live.request<PiCommands>({ type: "get_commands" });
  const listed = piCommands.filter((command) => !ENGINE_COMMANDS.has(command.name));
  return listed.map(({ name, description, source }) => ({ name, description: description ?? null, source }));
}

async function runCommand(sessions: Sessions, input: RunCommandInput): Promise<TurnId | null> {
  const command = (await listCommands(sessions, input.id)).find((listed) => listed.name === input.name);
  if (command === undefined) throw new EngineError("not_found", `Session ${input.id} offers no command "${input.name}"`);

  const text = input.args === undefined ? `/${input.name}` : `/${input.name} ${input.args}`;
  if (command.source !== "extension") return sessions.send(input.id, { text, images: [] });
  await runExtensionCommand(sessions, input.id, text);
  return null;
}

async function runExtensionCommand(sessions: Sessions, id: SessionId, text: string): Promise<void> {
  const prompt = (live: LiveSession) => live.request({ type: "prompt", message: text });
  const live = sessions.liveSessionOf(id);
  const isTurnRunningInPi = live !== undefined && sessions.runningTurnOf(id) !== undefined;
  if (isTurnRunningInPi) {
    await prompt(live);
    return;
  }
  await sessions.writeThroughPi(id, prompt);
}
