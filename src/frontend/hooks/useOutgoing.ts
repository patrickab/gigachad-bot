// A message a document sends to its chat, whose panel opens for it: held until the thread is read, given back when it cannot go out.
"use client"

import { useEffect, useEffectEvent, useState } from "react"

export interface WaitingMessage {
  text: string
  /** Whether the thread took it; the view tells the user why not, unless `reason` does. */
  settle: (isSent: boolean, reason?: string) => void
}

export interface OutgoingText {
  /** Answers the message to the one view that sends it, null to any later call. */
  take: () => WaitingMessage | null
}

export interface Outgoing {
  outgoing: OutgoingText | null
  /** Answers whether the thread took `text`; the chat tells the user why not. Rejects with the reason when the chat could not open. */
  submit: (text: string) => Promise<boolean>
}

/** How bringing a chat into view went: `true` at once, else whether it came, once that is decided. */
export type Opening = true | Promise<boolean>

/** Gives `outgoing` back when the chat it waits for `hasFailed` to open. */
export function useRefusedOutgoing(outgoing: OutgoingText | null, hasFailed: boolean) {
  useEffect(() => { if (hasFailed) outgoing?.take()?.settle(false) }, [outgoing, hasFailed])
}

/** `isOpen` is whether the chat shows. One closed before it could send, that was refused its place, or that failed to open for the reason `failure`, sends nothing. */
export function useOutgoing({ isOpen, open, failure = null }: { isOpen: boolean; open: () => Opening; failure?: string | null }): Outgoing {
  const [outgoing, setOutgoing] = useState<OutgoingText | null>(null)
  // The message whose chat is still on its way: not open yet is no reason to give it back
  const [awaiting, setAwaiting] = useState<OutgoingText | null>(null)
  const submit = (text: string) => {
    const { promise, resolve, reject } = Promise.withResolvers<boolean>()
    let isTaken = false
    const settle = (isSent: boolean, reason?: string) => {
      setOutgoing((current) => current === message ? null : current)
      if (reason === undefined) resolve(isSent)
      else reject(new Error(reason))
    }
    const message: OutgoingText = {
      take: () => {
        if (isTaken) return null
        isTaken = true
        return { text, settle }
      },
    }
    const opening = open()
    setOutgoing(message)
    if (opening instanceof Promise) {
      setAwaiting(message)
      void opening.then((isShown) => {
        setAwaiting((current) => current === message ? null : current)
        if (!isShown) message.take()?.settle(false)
      })
    }
    return promise
  }
  const isStranded = outgoing !== null && outgoing !== awaiting && (!isOpen || failure !== null)
  const giveBack = useEffectEvent(() => outgoing?.take()?.settle(false, failure ?? undefined))
  useEffect(() => { if (isStranded) giveBack() }, [isStranded])
  // The document is gone before its chat could take the message
  useEffect(() => () => { giveBack() }, [])
  return { outgoing, submit }
}
