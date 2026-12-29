/**
 * Pi extension that appends the user's long-term memory (rules, pinned topics, topic index) to the system prompt.
 * The text is read once per session; a failed read warns once and leaves the thread without it.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { userMemoryPromptBlock } from "memory-store/user-memory";
import { errorMessage } from "../src/json.ts";

export default function (pi: ExtensionAPI) {
  let promptBlock: string | undefined;

  // Not read per turn: an unchanged system prompt keeps the prompt cache
  pi.on("session_start", async (_event, ctx) => {
    promptBlock = undefined;
    try {
      promptBlock = await userMemoryPromptBlock({});
    } catch (error) {
      ctx.ui.notify(`User memory unavailable, this thread runs without it: ${errorMessage(error)}`, "warning");
    }
  });

  pi.on("before_agent_start", (event) => {
    if (promptBlock === undefined) return;
    return { systemPrompt: `${event.systemPrompt}\n\n${promptBlock}` };
  });
}
