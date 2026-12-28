// Lists the commands a session offers (Pi's extension commands, prompt templates and skills) and runs one. A prompt
// template or skill runs as a turn and answers its id; an extension command runs at once and answers `null`.
import { EngineError, type HarnessCommand, type SessionId, type TurnId } from "harness-bridge";

import { ENGINE_COMMANDS } from "../piExtension";
import { COMMAND_METHODS, OPERATIONS, type RunCommandInput } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

type PiCommands = { commands: { name: string; description?: string; source: HarnessCommand["source"] }[] };

const commands: OperationGroup = {
  ...OPERATIONS.commands,
  register: ({ service, sessions }) => {
    service.registerMethod(COMMAND_METHODS.commands, (input) => listCommands(sessions, input.id));
    service.registerMethod(COMMAND_METHODS.runCommand, (input) => runCommand(sessions, input));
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
  // The command's handler may write the session file: outside a turn it needs the writer lock
  await sessions.writeThroughPi(id, prompt);
}
