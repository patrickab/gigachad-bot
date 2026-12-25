/**
 * Pi extension of coding threads, the only ones that remember (`roles/coding.role.md` lists it and the memory tools):
 * appends memory-store's user memory prompt block (the memory rules, pinned topics in full, the topic tree index) to the
 * system prompt, so the model knows the rules and the topics without a tool call (contract user-memory-plugin).
 *
 * - Consumes: `userMemoryPromptBlock` of `memory-store/user-memory`, resolved from genai-host's packages; no `root`, so
 *   the library default (`MEMORY_STORE_ROOT`, else `~/.pi/memory_store`) as for genai-host's memory tools
 * - Provides: the block, unchanged, after the system prompt of every turn
 *
 * The block is read once per session and stays the same text for its turns, so the prompt cache holds; the memory
 * tools read live state. A failed read leaves the thread without the block and says so once: memory never fails a thread.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { userMemoryPromptBlock } from "memory-store/user-memory";

export default function (pi: ExtensionAPI) {
  let promptBlock: string | undefined;

  pi.on("session_start", async (_event, ctx) => {
    promptBlock = undefined;
    try {
      promptBlock = await userMemoryPromptBlock({});
    } catch (error) {
      ctx.ui.notify(`User memory unavailable, this thread runs without it: ${error instanceof Error ? error.message : String(error)}`, "warning");
    }
  });

  pi.on("before_agent_start", (event) => {
    if (promptBlock === undefined) return;
    return { systemPrompt: `${event.systemPrompt}\n\n${promptBlock}` };
  });
}
