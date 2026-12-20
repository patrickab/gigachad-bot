// Wire shapes of the decision asks and "Decided for you" API (`/api/decisions`, contract decision-asks-api): JSON keys exactly as sent.
// Consumed by lib/backend/api/decisions.ts and the factory sidebar's Decide inbox (features/pi/decideInbox.ts).

/** Who asks or decided: a session, a wave or a task; at least one is non-null. */
export interface Asker {
  session: string | null
  wave: string | null
  task: string | null
}

export interface AskOption {
  label: string
  implications: string
  recommended: boolean
}

/** `option`: index into the ask's options, null for an own answer; `text`: what was delivered. */
export interface AskAnswer {
  option: number | null
  text: string
  at: string
}

export type Delivery = "sent" | "pending" | "failed"

/** A structured ask; `answer` and `delivery` are null while it is open. */
export interface Ask {
  id: string
  at: string
  /** One line. */
  question: string
  /** Markdown, 2-3 sentences. */
  problem: string
  /** Markdown. */
  implications: string
  /** Exactly one is `recommended`. */
  options: AskOption[]
  /** The label of the option the asker takes if unanswered. */
  default: string | null
  asker: Asker
  answer: AskAnswer | null
  delivery: Delivery | null
  deliveryError: string | null
}

export interface NewAsk {
  question: string
  problem: string
  implications: string
  options: AskOption[]
  default?: string | null
  asker: Asker
}

/** Exactly one: an option's index, or the owner's own non-empty text. */
export type AskAnswerChoice = { option: number } | { text: string }

export interface Overrule {
  correction: string
  at: string
  delivery: Delivery
  deliveryError: string | null
}

/** A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`. */
export interface DecidedEntry {
  id: string
  at: string
  /** One line. */
  what: string
  /** The rejected alternative; null where none was recorded. */
  alternative: string | null
  decidedBy: string
  decider: Asker
  overrule: Overrule | null
}

export interface NewDecidedEntry {
  what: string
  alternative?: string | null
  decidedBy: string
  decider: Asker
}

/** `decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet. */
export interface OverruleRequest {
  id: string
  correction: string
  decider: Asker
}
