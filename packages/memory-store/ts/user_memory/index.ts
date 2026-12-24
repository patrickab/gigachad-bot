/**
 * Library entry of the user_memory plugin, published as `memory-store/user-memory` (package.json `exports`).
 *
 * - Re-exports exactly the entry of contract user-memory-plugin: reads (topics.ts), the writer (edit.ts),
 *   the agent tools (tools.ts) and the rules and prompt block (prompt.ts)
 * - Beyond the contract only the type `UserMemoryToolContext` (the context of `callUserMemoryTool`)
 * - gigachad-bot imports this file as source: no module behind it may import a non-TypeScript file or read one at import
 * - Nothing here is reached through the root entry ts/index.ts; index.test.ts type-checks the consumer's imports
 */
export { editTopics } from "./edit.ts";
export { USER_MEMORY_RULES, userMemoryPromptBlock } from "./prompt.ts";
export { callUserMemoryTool, USER_MEMORY_TOOLS, type UserMemoryToolContext, type UserMemoryToolName } from "./tools.ts";
export {
  readTopic,
  topicTree,
  UserMemoryError,
  type EditResult,
  type Topic,
  type TopicEdit,
  type TopicFact,
  type TopicNode,
  type UserMemoryErrorCode,
  type UserMemoryOptions,
} from "./topics.ts";
