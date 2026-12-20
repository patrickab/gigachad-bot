// Shapes of the memory-store REST API (`/api/memory`): memory_stores hold directories, memories (fact lists) and documents (markdown).
// - Answers are the frontend's names for the generated schema types (`generated/openapi.ts`), the backend's models own them
// - Narrowed where the views rely on more than the schema says: a fact's `updated` (the API reads cast to it)
// - `MemoryOp` stays hand-written: the backend takes ops as free JSON and reports a malformed one in its result
// - Consumed by lib/client/api/memory.ts and the memory views (features/memory)
import type { components } from "@/lib/client/generated/openapi"

type Schemas = components["schemas"]

/** A memory in a listing: `path` is memory_store-relative without extension, `error` marks a file the store could not read. */
export type MemoryEntry = Schemas["MemoryEntry"]

/** A document in a listing: `path` is memory_store-relative and ends in `.md`. */
export type DocumentEntry = Schemas["DocumentEntry"]

/** One level of a root or memory_store: `memory_stores` are root-relative, everything else memory_store-relative. */
export type MemoryListing = Schemas["MemoryListing"]

/** An active fact of a memory; `updated` narrowed to non-null, as the memory views sort by it (the schema allows null). */
export type Fact = Schemas["Fact"] & { updated: string }

/** A memory's description and facts (`kind: "memory"`), or a document's text (`kind: "document"`). */
export type MemoryRead = (Omit<Schemas["MemoryFacts"], "facts"> & { facts: Fact[] }) | Schemas["MemoryDocument"]

/** One write of a batch. `update` replaces a fact under a new id, `retire` hides it, `describe` sets a memory's description. */
export type MemoryOp =
  | { op: "add"; path: string; text: string; description?: string }
  | { op: "update"; path: string; id: string; text: string; description?: string }
  | { op: "retire"; path: string; id: string; description?: string }
  | { op: "describe"; path: string; description: string }
  | { op: "write_doc"; path: string; text: string }

/** Outcome of one op, in batch order; `id` is the new fact's id for add and update. */
export type MemoryOpResult = Schemas["MemoryOpResult"]
