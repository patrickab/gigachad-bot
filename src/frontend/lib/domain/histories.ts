// Types of saved chats as `/api/chat-histories` answers them.
import type { components } from "@/lib/client/generated/openapi"
import type { Message, Usage } from "./types"

type Schemas = components["schemas"]

export type ChatHistoriesResponse = Schemas["ChatHistoriesResponse"]

/** Empty for a chat that cannot be read; `qa_count` is null when its messages are malformed. */
export type BranchMeta = Partial<Schemas["BranchMeta"]>

export type BranchChild = Schemas["BranchChild"]

/** A saved chat as `GET /chat-histories/<file>` returns it, with the revision it was read at. */
export type ChatHistory = Omit<Schemas["ChatHistory"], "messages" | "usage"> & { messages: Message[]; usage: Usage | null }
