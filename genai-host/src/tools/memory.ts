// The `memory_tree`, `memory_read`, `memory_remember` and `memory_edit` tools of gigachad's MCP tool server
// (contracts user-memory-wiring and user-memory-plugin): a thin adapter over memory-store's user_memory plugin.
// - Serves `USER_MEMORY_TOOLS` unchanged and passes the model's arguments unchanged to `callUserMemoryTool`: no
//   validation, formatting or memory rules of gigachad's own
// - No `root`: the library default (`~/.pi/memory_store`, or `MEMORY_STORE_ROOT`) is the host's one user memory
// - Every change records its actor: `thread:<session>` of the calling engine session, `chat:<id>` of a plain chat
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
