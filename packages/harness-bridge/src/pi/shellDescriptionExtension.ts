// Pi extension of the Pi engine, loaded into every Pi process the service starts: Pi's `bash` tool with one more input,
// `description`, the model's few words on what the command is for. Consumers show it as the call's title
// (`tool_call.input.description`).
// - It comes first, so it is known while the model still writes the command. It is optional: a codemode script and the
//   conversations of before call the tool without it
// - Execution is Pi's own and ignores it. An override does not get the user's shell settings (`shellPath`,
//   `shellCommandPrefix`), so each call asks Pi for the
//   session's loaded ones, which hold a project's only when Pi trusts the project
// - `defaultActive: false`: the override never switches the tool on, only the session's own tool selection does
// - Registered at `session_start`, and not when another extension replaced `bash` already (that one stays): Pi exits at
//   startup when two extensions register one tool while they load
// - A file of its own because it needs Pi's package at load, which `piExtension.ts` must not import: the service imports
//   that one for its constants
// - Loaded from a copy (`launch.ts`), so it imports no file of this project: hence its own expansion of a leading `~`,
//   which Pi leaves in the `shellPath` it hands out
import { homedir } from "node:os";

import { createBashToolDefinition, type ExtensionAPI } from "@earendil-works/pi-coding-agent";

const DESCRIPTION_GUIDE =
  "What this command is for, shown to the user as the title of the call: 3 to 8 words starting with an imperative verb, " +
  'e.g. "Investigate failing notebook styles". No trailing period.';

export default function shellDescriptionExtension(pi: ExtensionAPI): void {
  pi.on("session_start", () => {
    const current = pi.getAllTools().find((tool) => tool.name === "bash");
    if (current?.sourceInfo.source === "builtin") pi.registerTool(describedBash(pi));
  });
}

function describedBash(pi: ExtensionAPI): ReturnType<typeof createBashToolDefinition> {
  const bash = createBashToolDefinition(process.cwd());
  const properties = { description: { type: "string", description: DESCRIPTION_GUIDE }, ...bash.parameters.properties };
  return {
    ...bash,
    defaultActive: false,
    parameters: { ...bash.parameters, properties } as typeof bash.parameters,
    execute(callId, input, signal, onUpdate, context) {
      const { shellCommandPrefix, shellPath } = pi.getSettings();
      const options = { commandPrefix: shellCommandPrefix, shellPath: shellPath?.replace(/^~(?=\/|$)/, homedir()) };
      return createBashToolDefinition(context.cwd, options).execute(callId, input, signal, onUpdate, context);
    },
  };
}
