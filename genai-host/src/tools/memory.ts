// The `memory_*` tools: memory-store's user memory tools, unchanged. Each change records the calling thread or chat.
import type { Tool } from "harness-bridge/tools";
import { callUserMemoryTool, USER_MEMORY_TOOLS } from "memory-store/user-memory";
import { CHAT_ROLE } from "./chatTools.ts";
import type { ToolFactory } from "./deps";

export const memoryTools: ToolFactory = () =>
  USER_MEMORY_TOOLS.map(
    (definition): Tool => ({
      name: definition.name,
      description: definition.description,
      inputSchema: definition.inputSchema,
      call: (input, context) => callUserMemoryTool(definition.name, input, { actor: `${context.role === CHAT_ROLE ? "chat" : "thread"}:${context.session}` }),
    }),
  );
