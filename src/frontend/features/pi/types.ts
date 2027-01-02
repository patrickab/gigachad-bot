/** The subset of Pi's shapes the app reads: custom messages and their content. */

import type { ImageContent, TextContent } from "@/features/conversation/tools/types"

export type { ImageContent, TextContent, ToolCall, ToolRun } from "@/features/conversation/tools/types"

/** `details` is the sending extension's own data for its renderer, never sent to the model. */
export interface CustomMessage { role: "custom"; customType: string; content: string | (TextContent | ImageContent)[]; display: boolean; details?: unknown; timestamp: number }
