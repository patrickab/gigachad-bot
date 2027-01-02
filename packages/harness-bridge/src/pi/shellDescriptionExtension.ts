// Pi extension that gives the `bash` tool an optional `description` input, the model's few words on what the command
// is for, shown as the call's title. Its commands lack the variables the session's launch names as withheld; while any
// are named it also replaces another extension's `bash`, if it loads before that one.

// Loaded from a copy, so it may import packages but no file of this project.
import { homedir } from "node:os";

import type { BashSpawnHook, createBashToolDefinition, ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** Names, as a JSON list, the variables of the Pi process that the session's shell commands must not find. */
export const WITHHELD_NAMES_VARIABLE = "HARNESS_BRIDGE_WITHHELD_NAMES";

const DESCRIPTION_GUIDE =
  "What this command is for, shown to the user as the title of the call: 3 to 8 words starting with an imperative verb, " +
  'e.g. "Investigate failing notebook styles". No trailing period.';

export default function shellDescriptionExtension(pi: ExtensionAPI): void {
  // Not at load time: Pi exits at startup when two loading extensions register one tool.
  pi.on("session_start", async () => {
    const current = pi.getAllTools().find((tool) => tool.name === "bash");
    const isWithholding = process.env[WITHHELD_NAMES_VARIABLE] !== undefined;
    // Another extension's `bash` would run its commands with the withheld variables.
    const isReplaceable = current?.sourceInfo.source === "builtin" || (current !== undefined && isWithholding);
    if (!isReplaceable) return;
    // On first use: the service imports this file for its constant.
    const { createBashToolDefinition } = await import("@earendil-works/pi-coding-agent");
    pi.registerTool(describedBash(pi, createBashToolDefinition));
  });
}

function describedBash(pi: ExtensionAPI, createBash: typeof createBashToolDefinition): ReturnType<typeof createBashToolDefinition> {
  const bash = createBash(process.cwd());
  // First, so that it is known while the model still writes the command.
  const properties = { description: { type: "string", description: DESCRIPTION_GUIDE }, ...bash.parameters.properties };
  return {
    ...bash,
    defaultActive: false,
    parameters: { ...bash.parameters, properties } as typeof bash.parameters,
    execute(callId, input, signal, onUpdate, context) {
      // An override does not get the user's shell settings, and Pi leaves a leading `~` in `shellPath`.
      const { shellCommandPrefix, shellPath } = pi.getSettings();
      const options = {
        commandPrefix: shellCommandPrefix,
        shellPath: shellPath?.replace(/^~(?=\/|$)/, homedir()),
        spawnHook: withholdingSpawnHook(),
      };
      return createBash(context.cwd, options).execute(callId, input, signal, onUpdate, context);
    },
  };
}

/** `undefined` where the launch withholds nothing. */
function withholdingSpawnHook(): BashSpawnHook | undefined {
  const withheldList = process.env[WITHHELD_NAMES_VARIABLE];
  if (withheldList === undefined) return undefined;
  const withheldNames = new Set([...(JSON.parse(withheldList) as string[]), WITHHELD_NAMES_VARIABLE]);
  return (spawn) => ({
    ...spawn,
    env: Object.fromEntries(Object.entries(spawn.env).filter(([name]) => !withheldNames.has(name))),
  });
}
