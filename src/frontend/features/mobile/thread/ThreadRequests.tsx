// What an agent thread waits on the user for, answerable at phone width: its open dialog (select, confirm, input) and its
// secret requests, or why those could not be read. A secret's value is never shown back.
"use client"

import { useState, type FormEvent, type ReactNode } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { useThreadActions, useThreadSelector } from "@/features/threads/useThread"
import { isPasskeyRequest, PasskeyApproval, passkeyRequestTitle } from "@/features/threads/PasskeyApproval"
import { useThreadSecrets } from "@/features/threads/useThreadSecrets"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import type { Json, LiveThreadState } from "@/lib/client"
import type { DialogRequest, OpenSecretRequest, PasskeyApprovalAnswer } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { FIELD, PRIMARY_BUTTON, QUIET_BUTTON } from "../ui"

const ANSWER_FAILED = "The answer could not be sent"

const selectDialog = (state: LiveThreadState) => state.thread.transcript.dialog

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
  const { run, pending: isBusy, error } = useAsyncAction(onAnswer, ANSWER_FAILED)
  const answer = (value: Json) => void run(value)
  const submitText = (event: FormEvent) => {
    event.preventDefault()
    answer({ value: text })
  }
  const cancel = <button type="button" disabled={isBusy} onClick={() => answer({ cancelled: true })} className={QUIET_BUTTON}>Cancel</button>

  return (
    <RequestCard label="Dialog" title={request.title} message={request.message}>
      {request.kind === "select" && (
        <div className="flex flex-col gap-1.5">
          {request.options.map((option) => (
            <button key={option} type="button" disabled={isBusy} onClick={() => answer({ value: option })} className={cn(QUIET_BUTTON, "justify-start text-left")}>
              {option}
            </button>
          ))}
          <div className="flex justify-end">{cancel}</div>
        </div>
      )}
      {request.kind === "confirm" && (
        <div className="flex justify-end gap-2">
          {cancel}
          <button type="button" disabled={isBusy} onClick={() => answer({ confirmed: false })} className={QUIET_BUTTON}>No</button>
          <button type="button" disabled={isBusy} onClick={() => answer({ confirmed: true })} className={PRIMARY_BUTTON}>Yes</button>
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
            className={cn(FIELD, "resize-none")}
          />
          <div className="flex justify-end gap-2">
            {cancel}
            <button type="submit" disabled={isBusy} className={PRIMARY_BUTTON}>Submit</button>
          </div>
        </form>
      )}
      <ErrorText>{error}</ErrorText>
    </RequestCard>
  )
}

function SecretCard({ request, onAnswer, onApprove, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (answer: string) => Promise<void>
  onApprove: (approval: PasskeyApprovalAnswer) => Promise<void>
  onDecline: () => Promise<void>
}) {
  const [answer, setAnswer] = useState("")
  const { run, pending: isBusy, error } = useAsyncAction((settle: () => Promise<void>) => settle(), ANSWER_FAILED)
  const trimmedAnswer = answer.trim()
  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!trimmedAnswer || isBusy) return
    if (await run(() => onAnswer(trimmedAnswer))) setAnswer("")
  }

  if (isPasskeyRequest(request)) return (
    <RequestCard label={`Passkey ${request.name}`} title={passkeyRequestTitle(request)} message={request.purpose}>
      <ErrorText>{error}</ErrorText>
      <PasskeyApproval request={request} isBusy={isBusy} primaryClassName={PRIMARY_BUTTON} quietClassName={QUIET_BUTTON}
        onApprove={(approval) => void run(() => onApprove(approval))} onDecline={() => void run(onDecline)} />
    </RequestCard>
  )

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
          className={FIELD}
        />
        <ErrorText>{error}</ErrorText>
        <div className="flex justify-end gap-2">
          <button type="button" disabled={isBusy} onClick={() => void run(onDecline)} className={QUIET_BUTTON}>Decline</button>
          <button type="submit" disabled={isBusy || !trimmedAnswer} className={PRIMARY_BUTTON}>Answer</button>
        </div>
      </form>
    </RequestCard>
  )
}

export function ThreadRequests({ threadId }: { threadId: string }) {
  const dialog = useThreadSelector(threadId, selectDialog)
  const actions = useThreadActions(threadId)
  const secrets = useThreadSecrets(threadId)
  const extensionRequest = dialog?.request ?? null
  const hasNothingToShow = !extensionRequest && secrets.requests.length === 0 && !secrets.error
  if (hasNothingToShow) return null

  return (
    <div className="flex max-h-[50dvh] flex-col gap-2 overflow-y-auto px-3 pb-2">
      {extensionRequest && (
        <DialogCard
          key={extensionRequest.requestId}
          request={extensionRequest}
          onAnswer={(answer) => actions.answerDialog(extensionRequest.requestId, answer)}
        />
      )}
      <ErrorText>{secrets.error}</ErrorText>
      {secrets.requests.map((request) => (
        <SecretCard
          key={request.requestId}
          request={request}
          onAnswer={(answer) => secrets.answer(request.requestId, answer)}
          onApprove={(approval) => secrets.approve(request.requestId, approval)}
          onDecline={() => secrets.decline(request.requestId)}
        />
      ))}
    </div>
  )
}
