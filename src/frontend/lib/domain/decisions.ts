// Types of `/api/decisions`: decisions taken without the owner.
import type { components } from "@/lib/client/generated/openapi"

type Schemas = components["schemas"]

export type Overrule = Schemas["Overrule"]

export type DecidedEntry = Schemas["DecidedEntry"]

/** `session` as the entry shows it: the entries live in the factory, listed per session. */
export type OverruleRequest = Schemas["OverruleRequest"]
