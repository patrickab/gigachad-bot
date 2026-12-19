// One open secret request of an agent thread, answered with a reference (contract thread-view, "Secret requests").
// - The user types a `bw://item/field` or `op://vault/item/field` reference, never the value; the backend resolves it
// - A refused reference (the route's 422) shows its message in the card; the request stays open
// - Fed by `useThreadSecrets`; shown beside the thread view's composer
"use client"

import { useState } from "react"
import { ElevatedContainer } from "@/components/ui/ElevatedContainer"
import { ErrorText } from "@/components/ui/ErrorText"
import type { OpenSecretRequest } from "@/lib/domain/threads"

const FIELD_CLASS = "w-full rounded-lg border border-divider bg-paper px-2.5 py-1.5 text-xs text-ink-muted shadow-[var(--inner-highlight)] outline-none transition-colors placeholder-ink-faint focus:border-divider-strong focus:text-ink"
const PRIMARY_BUTTON_CLASS = "rounded-full border border-divider bg-surface-elevated px-3 py-1.5 text-xs font-medium text-ink-muted transition-colors hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted disabled:opacity-40"
const QUIET_BUTTON_CLASS = "rounded-full px-3 py-1.5 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:opacity-40"

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function SecretRequestCard({ request, onAnswer, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (reference: string) => Promise<void>
  onDecline: () => Promise<void>
}) {
  const [reference, setReference] = useState("")
  const [isBusy, setIsBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const trimmedReference = reference.trim()

  const settle = async (action: () => Promise<void>) => {
    setIsBusy(true)
    setError(null)
    try {
      await action()
    } catch (failure) {
      setError(messageOf(failure))
    } finally {
      setIsBusy(false)
    }
  }

  return (
    <ElevatedContainer role="group" aria-label={`Secret ${request.name}`}
      className="min-w-0 rounded-xl border border-divider/40 px-3 py-2.5 shadow-[var(--shadow-md)]">
      <form
        onSubmit={(event) => {
          event.preventDefault()
          if (trimmedReference && !isBusy) void settle(() => onAnswer(trimmedReference))
        }}
        className="flex flex-col gap-2"
      >
        <div className="min-w-0">
          <div className="break-words text-xs font-semibold text-ink">{request.name}</div>
          {request.purpose && <p className="break-words text-xs text-ink-subtle">{request.purpose}</p>}
        </div>
        <input
          type="text"
          aria-label="Reference"
          placeholder="bw://item/field or op://vault/item/field"
          value={reference}
          onChange={(event) => setReference(event.target.value)}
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
          <button type="submit" disabled={isBusy || !trimmedReference} className={PRIMARY_BUTTON_CLASS}>Answer</button>
        </div>
      </form>
    </ElevatedContainer>
  )
}
