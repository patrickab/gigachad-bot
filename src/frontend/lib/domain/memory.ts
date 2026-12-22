// Shapes of the host's user memory (memory-store's user_memory plugin, contract user-memory-plugin), served through the
// backend relay `/api/pi/memory/*` (contract user-memory-wiring).
// - Answers are the frontend's names for the generated schema types (`generated/openapi.ts`), named after the plugin's
// - `TopicEdit` stays hand-written: the relay takes edits as free JSON and the plugin reports a bad one in its result
// - Consumed by lib/client/api/memory.ts and the memory views (features/memory)
import type { components } from "@/lib/client/generated/openapi"

type Schemas = components["schemas"]

/** A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description. */
export type TopicNode = Schemas["TopicNode"]

/** A fact of a topic; `at`, `by` and `why` belong to its last change. */
export type TopicFact = Schemas["TopicFact"]

/** A topic with its facts. */
export type Topic = Schemas["Topic"]

/** One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`. */
export type TopicEdit =
  | { op: "create"; topic: string; descriptor: string }
  | { op: "describe"; topic: string; descriptor: string }
  | { op: "add"; topic: string; text: string; why: string }
  | { op: "update"; topic: string; id: string; text: string; why: string; expect?: string }
  | { op: "remove"; topic: string; id: string; why: string }

/** Outcome of one edit, in batch order; `id` is the new fact's id of an add. */
export type EditResult = Schemas["EditApplied"] | Schemas["EditFailed"]
