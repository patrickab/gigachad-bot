// What an agent thread waits on the user for, answerable at phone width: its open extension dialog (select, confirm,
// input) and its open secret requests.
// - The dialog comes from the transcript (`transcript.dialog`, type `extension`); a secret request is gigachad's, read
//   through `useThreadSecrets`, so a `secret` dialog of the transcript is not drawn twice
// - Answers keep the desktop's shapes: `{ value }`, `{ confirmed }`, `{ cancelled: true }`
// - A secret's value is never shown back and its input is cleared once the answer is sent
"use client"

import { useState, type FormEvent, type ReactNode } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { useThreadActions, useThreadSelector } from "@/features/threads/useThread"
import { useThreadSecrets } from "@/features/threads/useThreadSecrets"
import type { Json, LiveThreadState } from "@/lib/client"
import type { DialogRequest, OpenSecretRequest } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"

const BUTTON_CLASS = "min-h-11 min-w-11 rounded-full border border-divider px-4 text-sm text-ink-muted active:bg-hover disabled:opacity-40"
const PRIMARY_BUTTON_CLASS = cn(BUTTON_CLASS, "bg-surface-elevated font-medium text-ink")
const FIELD_CLASS = "w-full rounded-lg border border-divider bg-paper px-3 py-2.5 text-base text-ink outline-none placeholder:text-ink-faint focus:border-divider-strong"

const selectDialog = (state: LiveThreadState) => state.thread.transcript.dialog

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason)
}

/** Run `action` once at a time, keeping its failure's message. */
function useSettle() {
  const [isBusy, setIsBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const settle = async (action: () => Promise<void>): Promise<boolean> => {
    setIsBusy(true)
    setError(null)
    try {
      await action()
      return true
    } catch (failure) {
      setError(messageOf(failure))
      return false
    } finally {
      setIsBusy(false)
    }
  }
  return { isBusy, error, settle }
}

function RequestCard({ label, title, message, children }: { label: string; title: string; message?: string | null; children: ReactNode }) {
  return (
    <div role="group" aria-label={label} className="flex flex-col gap-2 rounded-xl border border-divider bg-surface-elevated px-3 py-2.5">
      <div className="min-w-0">
        <div className="break-words text-sm font-medium text-ink">{title}</div>
        {message && <p className="break-words text-sm text-ink-subtle">{message}</p>}
      </div>
      {children}
    </div>
  )
}

function DialogCard({ request, onAnswer }: { request: DialogRequest; onAnswer: (answer: Json) => Promise<void> }) {
  const [text, setText] = useState(request.kind === "input" ? request.prefill ?? "" : "")
  const { isBusy, error, settle } = useSettle()
  const answer = (value: Json) => void settle(() => onAnswer(value))
  const submitText = (event: FormEvent) => {
    event.preventDefault()
    answer({ value: text })
  }
  const cancel = <button type="button" disabled={isBusy} onClick={() => answer({ cancelled: true })} className={BUTTON_CLASS}>Cancel</button>

  return (
    <RequestCard label="Dialog" title={request.title} message={request.message}>
      {request.kind === "select" && (
        <div className="flex flex-col gap-1.5">
          {request.options.map((option) => (
            <button key={option} type="button" disabled={isBusy} onClick={() => answer({ value: option })} className={cn(BUTTON_CLASS, "text-left")}>
              {option}
            </button>
          ))}
          <div className="flex justify-end">{cancel}</div>
        </div>
      )}
      {request.kind === "confirm" && (
        <div className="flex justify-end gap-2">
          {cancel}
          <button type="button" disabled={isBusy} onClick={() => answer({ confirmed: false })} className={BUTTON_CLASS}>No</button>
          <button type="button" disabled={isBusy} onClick={() => answer({ confirmed: true })} className={PRIMARY_BUTTON_CLASS}>Yes</button>
        </div>
      )}
      {request.kind === "input" && (
        <form onSubmit={submitText} className="flex flex-col gap-2">
          <textarea
            aria-label={request.title}
            rows={request.multiline ? 5 : 1}
            placeholder={request.placeholder ?? undefined}
            value={text}
            onChange={(event) => setText(event.target.value)}
            disabled={isBusy}
            className={cn(FIELD_CLASS, "resize-none")}
          />
          <div className="flex justify-end gap-2">
            {cancel}
            <button type="submit" disabled={isBusy} className={PRIMARY_BUTTON_CLASS}>Submit</button>
          </div>
        </form>
      )}
      <ErrorText>{error}</ErrorText>
    </RequestCard>
  )
}

function SecretCard({ request, onAnswer, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (answer: string) => Promise<void>
  onDecline: () => Promise<void>
}) {
  const [answer, setAnswer] = useState("")
  const { isBusy, error, settle } = useSettle()
  const trimmedAnswer = answer.trim()
  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!trimmedAnswer || isBusy) return
    if (await settle(() => onAnswer(trimmedAnswer))) setAnswer("")
  }

  return (
    <RequestCard label={`Secret ${request.name}`} title={request.name} message={request.purpose}>
      <form onSubmit={(event) => void submit(event)} className="flex flex-col gap-2">
        <input
          type="password"
          aria-label="Secret value or reference"
          placeholder="Value, or bw://item/field / op://vault/item/field"
          value={answer}
          onChange={(event) => setAnswer(event.target.value)}
          disabled={isBusy}
          autoComplete="off"
          spellCheck={false}
          className={FIELD_CLASS}
        />
        <ErrorText>{error}</ErrorText>
        <div className="flex justify-end gap-2">
          <button type="button" disabled={isBusy} onClick={() => void settle(onDecline)} className={BUTTON_CLASS}>Decline</button>
          <button type="submit" disabled={isBusy || !trimmedAnswer} className={PRIMARY_BUTTON_CLASS}>Answer</button>
        </div>
      </form>
    </RequestCard>
  )
}

/** The thread's open dialog and secret requests as cards; nothing while none is open. */
export function ThreadRequests({ threadId }: { threadId: string }) {
  const dialog = useThreadSelector(threadId, selectDialog)
  const actions = useThreadActions(threadId)
  const secrets = useThreadSecrets(threadId)
  const extensionRequest = dialog?.type === "extension" ? dialog.request : null
  if (!extensionRequest && secrets.requests.length === 0) return null

  return (
    <div className="flex max-h-[50dvh] flex-col gap-2 overflow-y-auto px-3 pb-2">
      {extensionRequest && (
        <DialogCard
          key={extensionRequest.requestId}
          request={extensionRequest}
          onAnswer={(answer) => actions.answerDialog(extensionRequest.requestId, answer)}
        />
      )}
      {secrets.requests.map((request) => (
        <SecretCard
          key={request.requestId}
          request={request}
          onAnswer={(answer) => secrets.answer(request.requestId, answer)}
          onDecline={() => secrets.decline(request.requestId)}
        />
      ))}
    </div>
  )
}
