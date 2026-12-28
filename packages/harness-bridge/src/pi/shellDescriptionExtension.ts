// Pi extension that gives the `bash` tool an optional `description` input, the model's few words on what the command
// is for, shown as the call's title.

// Loaded from a copy, so it may import packages but no file of this project.
import { homedir } from "node:os";

import { createBashToolDefinition, type ExtensionAPI } from "@earendil-works/pi-coding-agent";

const DESCRIPTION_GUIDE =
  "What this command is for, shown to the user as the title of the call: 3 to 8 words starting with an imperative verb, " +
  'e.g. "Investigate failing notebook styles". No trailing period.';

export default function shellDescriptionExtension(pi: ExtensionAPI): void {
  // Not at load time: Pi exits at startup when two loading extensions register one tool.
  pi.on("session_start", () => {
    const current = pi.getAllTools().find((tool) => tool.name === "bash");
    if (current?.sourceInfo.source === "builtin") pi.registerTool(describedBash(pi));
  });
}

function describedBash(pi: ExtensionAPI): ReturnType<typeof createBashToolDefinition> {
  const bash = createBashToolDefinition(process.cwd());
  // First, so that it is known while the model still writes the command.
  const properties = { description: { type: "string", description: DESCRIPTION_GUIDE }, ...bash.parameters.properties };
  return {
    ...bash,
    defaultActive: false,
    parameters: { ...bash.parameters, properties } as typeof bash.parameters,
    execute(callId, input, signal, onUpdate, context) {
      // An override does not get the user's shell settings, and Pi leaves a leading `~` in `shellPath`.
      const { shellCommandPrefix, shellPath } = pi.getSettings();
      const options = { commandPrefix: shellCommandPrefix, shellPath: shellPath?.replace(/^~(?=\/|$)/, homedir()) };
      return createBashToolDefinition(context.cwd, options).execute(callId, input, signal, onUpdate, context);
    },
  };
}
