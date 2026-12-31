// The open secret requests of one agent thread, kept current while mounted, and their answers, which are only passed on.
import { useCallback, useEffect, useRef, useState } from "react"
import { useAreReadsDue } from "@/contexts/FirstPaintContext"
import {
  answerThreadSecret, approveThreadPasskey, declineThreadSecret, fetchThreadSecrets, liveThread, observeThreadSocket,
} from "@/lib/client"
import type { OpenSecretRequest, PasskeyApprovalAnswer, ThreadId } from "@/lib/domain/threads"
import { describeError } from "@/lib/utils"

export interface ThreadSecrets {
  requests: OpenSecretRequest[]
  /** The last read failed; `requests` keeps the list read before. */
  error: string | null
  /** Answer with a `bw://` or `op://` reference or a literal value; rejects with the reason when it is refused. */
  answer: (requestId: string, answer: string) => Promise<void>
  approve: (requestId: string, approval: PasskeyApprovalAnswer) => Promise<void>
  decline: (requestId: string) => Promise<void>
}

export function useThreadSecrets(threadId: ThreadId): ThreadSecrets {
  // Keyed by thread: after a thread switch the previous thread's list is not shown while the new one is read
  const [read, setRead] = useState<{ threadId: ThreadId; requests: OpenSecretRequest[]; error: string | null }>(
    { threadId, requests: [], error: null },
  )
  const readGeneration = useRef(0)

  const reread = useCallback(() => {
    const generation = ++readGeneration.current
    fetchThreadSecrets(threadId).then(
      (open) => {
        if (generation === readGeneration.current) setRead({ threadId, requests: open, error: null })
      },
      (failure: unknown) => {
        if (generation !== readGeneration.current) return
        const error = describeError(failure)
        setRead((previous) => ({ threadId, requests: previous.threadId === threadId ? previous.requests : [], error }))
      },
    )
  }, [threadId])

  const areReadsDue = useAreReadsDue()
  useEffect(() => {
    if (!areReadsDue) return
    const isThisThread = (changedThreadId: ThreadId) => changedThreadId === threadId
    const unobserve = observeThreadSocket({
      onSecretsChanged: (changedThreadId) => { if (isThisThread(changedThreadId)) reread() },
      // Changes before the subscription were not announced
      onSubscribed: (subscribedThreadId) => { if (isThisThread(subscribedThreadId)) reread() },
    })
    const release = liveThread(threadId).attach()
    // Another view may hold the thread already, then no subscription follows
    reread()
    return () => {
      readGeneration.current += 1
      release()
      unobserve()
    }
  }, [threadId, reread, areReadsDue])

  const answer = useCallback(async (requestId: string, secretAnswer: string) => {
    await answerThreadSecret(threadId, requestId, secretAnswer)
    reread()
  }, [threadId, reread])

  const approve = useCallback(async (requestId: string, approval: PasskeyApprovalAnswer) => {
    await approveThreadPasskey(threadId, requestId, approval)
    reread()
  }, [threadId, reread])

  const decline = useCallback(async (requestId: string) => {
    await declineThreadSecret(threadId, requestId)
    reread()
  }, [threadId, reread])

  const isCurrentThread = read.threadId === threadId
  return {
    requests: isCurrentThread ? read.requests : [],
    error: isCurrentThread ? read.error : null,
    answer,
    approve,
    decline,
  }
}
