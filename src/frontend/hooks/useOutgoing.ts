// A message a document sends to its chat, whose panel opens for it: held until the thread is read, given back when it cannot go out.
"use client"

import { useEffect, useEffectEvent, useState } from "react"

/** A message a document sends in its chat's thread, once that is read (`ThreadView`). */
export interface OutgoingText {
  text: string
  /** True for the one view that sends it: a view mounted again meanwhile must not. */
  claim: () => boolean
  /** Whether the thread took it; the view tells the user why not, unless `reason` does. */
  onSettled: (isSent: boolean, reason?: string) => void
}

export interface Outgoing {
  outgoing: OutgoingText | null
  /** Answers whether the thread took `text`; the chat tells the user why not. Rejects with the reason when the chat could not open. */
  submit: (text: string) => Promise<boolean>
}

/** Gives `outgoing` back when the chat it waits for `hasFailed` to open. */
export function useRefusedOutgoing(outgoing: OutgoingText | null, hasFailed: boolean) {
  useEffect(() => { if (hasFailed && outgoing?.claim()) outgoing.onSettled(false) }, [outgoing, hasFailed])
}

/** `isOpen` is whether the chat shows. One closed before it could send, or that failed to open for the reason `failure`, sends nothing. */
export function useOutgoing({ isOpen, open, failure = null }: { isOpen: boolean; open: () => void; failure?: string | null }): Outgoing {
  const [outgoing, setOutgoing] = useState<OutgoingText | null>(null)
  const submit = (text: string) => {
    const { promise, resolve, reject } = Promise.withResolvers<boolean>()
    let isClaimed = false
    open()
    setOutgoing({
      text,
      claim: () => { const isFree = !isClaimed; isClaimed = true; return isFree },
      onSettled: (isSent, reason) => {
        setOutgoing(null)
        if (reason === undefined) resolve(isSent)
        else reject(new Error(reason))
      },
    })
    return promise
  }
  const isStranded = outgoing !== null && (!isOpen || failure !== null)
  const giveBack = useEffectEvent(() => { if (outgoing?.claim()) outgoing.onSettled(false, failure ?? undefined) })
  useEffect(() => { if (isStranded) giveBack() }, [isStranded])
  // The document is gone before its chat could take the message
  useEffect(() => () => giveBack(), [])
  return { outgoing, submit }
}
