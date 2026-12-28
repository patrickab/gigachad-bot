// Types of the user memory, a tree of topics with facts, as `/api/pi/memory/*` serves it.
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
