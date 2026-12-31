// The card that asks the user for a secret an agent needs: a reference to a password manager or the value itself, never shown.
// A request for a passkey is only approved or declined. A refused answer says why and leaves the request open.
"use client"

import { useState } from "react"
import { PRIMARY_BUTTON_CLASS, QUIET_BUTTON_CLASS } from "@/components/ui/controlClasses"
import { ElevatedContainer } from "@/components/ui/ElevatedContainer"
import { ErrorText } from "@/components/ui/ErrorText"
import type { OpenSecretRequest, PasskeyApprovalAnswer } from "@/lib/domain/threads"
import { describeError } from "@/lib/utils"
import { isPasskeyRequest, PasskeyApproval, passkeyRequestTitle } from "./PasskeyApproval"

const CARD_CLASS = "min-w-0 rounded-xl border border-divider/40 px-3 py-2.5 shadow-[var(--shadow-md)]"
const FIELD_CLASS = "w-full rounded-lg border border-divider bg-paper px-2.5 py-1.5 text-xs text-ink-muted shadow-[var(--inner-highlight)] outline-none transition-colors placeholder-ink-faint focus:border-divider-strong focus:text-ink"

export function SecretRequestCard({ request, onAnswer, onApprove, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (answer: string) => Promise<void>
  onApprove: (approval: PasskeyApprovalAnswer) => Promise<void>
  onDecline: () => Promise<void>
}) {
  const [answer, setAnswer] = useState("")
  const [isBusy, setIsBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const trimmedAnswer = answer.trim()

  const settle = async (action: () => Promise<void>) => {
    setIsBusy(true)
    setError(null)
    try {
      await action()
      setAnswer("")
    } catch (failure) {
      setError(describeError(failure))
    } finally {
      setIsBusy(false)
    }
  }

  if (isPasskeyRequest(request)) return (
    <ElevatedContainer role="group" aria-label={`Passkey ${request.name}`} className={CARD_CLASS}>
      <div className="flex flex-col gap-2">
        <div className="min-w-0">
          <div className="break-words text-xs font-semibold text-ink">{passkeyRequestTitle(request)}</div>
          <p className="break-words text-xs text-ink-subtle">{request.purpose}</p>
        </div>
        <ErrorText>{error}</ErrorText>
        <PasskeyApproval request={request} isBusy={isBusy} primaryClassName={PRIMARY_BUTTON_CLASS} quietClassName={QUIET_BUTTON_CLASS}
          onApprove={(approval) => void settle(() => onApprove(approval))} onDecline={() => void settle(onDecline)} />
      </div>
    </ElevatedContainer>
  )

  return (
    <ElevatedContainer role="group" aria-label={`Secret ${request.name}`}
      className={CARD_CLASS}>
      <form
        onSubmit={(event) => {
          event.preventDefault()
          if (trimmedAnswer && !isBusy) void settle(() => onAnswer(trimmedAnswer))
        }}
        className="flex flex-col gap-2"
      >
        <div className="min-w-0">
          <div className="break-words text-xs font-semibold text-ink">{request.name}</div>
          {request.purpose && <p className="break-words text-xs text-ink-subtle">{request.purpose}</p>}
        </div>
        <input
          type="password"
          aria-label="Secret value or reference"
          placeholder="Value, or bw://item/field / op://vault/item/field"
          value={answer}
          onChange={(event) => setAnswer(event.target.value)}
          disabled={isBusy}
          className={FIELD_CLASS}
          autoComplete="off"
          spellCheck={false}
        />
        <ErrorText>{error}</ErrorText>
        <div className="flex justify-end gap-1">
          <button type="button" disabled={isBusy} onClick={() => void settle(onDecline)} className={QUIET_BUTTON_CLASS}>
            Decline
          </button>
          <button type="submit" disabled={isBusy || !trimmedAnswer} className={PRIMARY_BUTTON_CLASS}>Answer</button>
        </div>
      </form>
    </ElevatedContainer>
  )
}
