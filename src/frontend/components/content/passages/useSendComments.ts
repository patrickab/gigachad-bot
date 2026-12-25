// Sending every waiting comment of a recipient as one message: they leave the bar only once the message went out.
"use client"

import { useState } from "react"
import { describeError } from "@/lib/utils"
import { commentsFor, removeSentComments } from "./commentStore"
import { commentsMessage } from "./passage"

/** `prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message. */
export function useSendComments(recipient: string, { prepare, submit, onError }: {
  prepare?: () => Promise<void>
  submit: (message: string) => Promise<boolean>
  onError: (message: string | null) => void
}) {
  const [isSending, setSending] = useState(false)
  const send = async () => {
    if (isSending) return
    setSending(true)
    onError(null)
    try {
      await prepare?.()
      const comments = commentsFor(recipient)
      if (comments.length > 0 && await submit(commentsMessage(comments))) removeSentComments(recipient, comments)
    } catch (reason) {
      onError(`The comments were not sent: ${describeError(reason)}`)
    } finally {
      setSending(false)
    }
  }
  return { isSending, send: () => void send() }
}
