// Closing decisions without an answer: one leaves its list at once and comes back with the reason when that is refused.
import { useState } from "react"
import { briefingsResource, rejectDecision } from "@/lib/client"
import type { SessionDecision } from "@/lib/domain/threads"
import { errorMessage } from "@/lib/utils"

/** What a rejection is about: the same code may ask anew later. */
const askedQuestion = ({ code, askedAt }: SessionDecision) => `${code} ${askedAt}`

/** Held by the list of a thread's decisions, so that it knows when none is left. */
export function useRejections(threadId: string) {
  const [rejected, setRejected] = useState<ReadonlySet<string>>(new Set())
  const [errors, setErrors] = useState<Readonly<Record<string, string>>>({})
  const reject = async (decision: SessionDecision, dropAnswer: () => void) => {
    const question = askedQuestion(decision)
    setRejected((known) => new Set(known).add(question))
    try {
      await rejectDecision(threadId, decision)
    } catch (cause) {
      setRejected((known) => new Set([...known].filter((other) => other !== question)))
      setErrors((known) => ({ ...known, [question]: errorMessage(cause, "Could not reject the decision") }))
      return
    }
    dropAnswer()
    await briefingsResource.load().catch(() => {})
  }
  return {
    reject: (decision: SessionDecision, dropAnswer: () => void) => void reject(decision, dropAnswer),
    isRejected: (decision: SessionDecision) => rejected.has(askedQuestion(decision)),
    errorOf: (decision: SessionDecision) => errors[askedQuestion(decision)] ?? null,
  }
}
