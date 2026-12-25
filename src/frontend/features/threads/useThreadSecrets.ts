// The open secret requests of one agent thread (contract thread-view, "Secret requests"), for `SecretRequestCard`.
// - Not transcript items: gigachad's backend holds them (`GET /api/threads/{id}/secrets`), not the engine
// - Read on mount (another view may already hold the thread, so no subscribe follows) and re-read on the socket's
//   `secrets_changed` for this thread, on every subscribe of it (frames may have been missed) and after an answer or
//   decline; an outdated read's answer is dropped
// - Holds the thread on the socket through `liveThread`, shared with the thread view, so its frames arrive
// - The answer is a `bw://` / `op://` reference or a literal value; it is only passed on, never stored or shown
import { useCallback, useEffect, useRef, useState } from "react"
import {
  answerThreadSecret, declineThreadSecret, fetchThreadSecrets, liveThread, observeThreadSocket,
} from "@/lib/client"
import type { OpenSecretRequest, ThreadId } from "@/lib/domain/threads"
import { describeError } from "@/lib/utils"

export interface ThreadSecrets {
  requests: OpenSecretRequest[]
  /** The last read failed; `requests` keeps the list read before. */
  error: string | null
  /** Rejects with the route's message when the answer is refused (malformed or unresolvable reference). */
  answer: (requestId: string, answer: string) => Promise<void>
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

  useEffect(() => {
    const isThisThread = (changedThreadId: ThreadId) => changedThreadId === threadId
    const unobserve = observeThreadSocket({
      onSecretsChanged: (changedThreadId) => { if (isThisThread(changedThreadId)) reread() },
      onSubscribed: (subscribedThreadId) => { if (isThisThread(subscribedThreadId)) reread() },
    })
    const release = liveThread(threadId).attach()
    reread()
    return () => {
      readGeneration.current += 1
      release()
      unobserve()
    }
  }, [threadId, reread])

  const answer = useCallback(async (requestId: string, secretAnswer: string) => {
    await answerThreadSecret(threadId, requestId, secretAnswer)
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
    decline,
  }
}
