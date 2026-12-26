// Wire shapes of the decision asks and "Decided for you" API (`/api/decisions`, contract decision-asks-api): the frontend's
// names for the generated schema types, so features keep importing them from here.
// - The backend's models own the shapes (`generated/openapi.ts`); nothing here narrows or extends them
// - Consumed by lib/client/api/decisions.ts and the factory sidebar's Decide inbox (features/factory/panel/decideInbox.ts)
import type { components } from "@/lib/client/generated/openapi"

type Schemas = components["schemas"]

/** A structured ask; `answer` and `delivery` are null while it is open. */
export type Ask = Schemas["Ask"]

/** Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else). */
export type AskAnswerChoice = Schemas["AnswerRequest"]

export type Overrule = Schemas["Overrule"]

/** A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`. */
export type DecidedEntry = Schemas["DecidedEntry"]

/** `decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet. */
export type OverruleRequest = Schemas["OverruleRequest"]
