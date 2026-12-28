// Types of `/api/decisions`: questions that wait for the owner and decisions taken without them.
import type { components } from "@/lib/client/generated/openapi"

type Schemas = components["schemas"]

/** A structured ask; `answer` and `delivery` are null while it is open. */
export type Ask = Schemas["Ask"]

/** Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else). */
export type AskAnswerChoice = Schemas["AnswerRequest"]

export type Overrule = Schemas["Overrule"]

/** A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`. */
export type DecidedEntry = Schemas["DecidedEntry"]

/** `decider` as the entry shows it; needed for a `factory:` entry that is not stored yet. */
export type OverruleRequest = Schemas["OverruleRequest"]
