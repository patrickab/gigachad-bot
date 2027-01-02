// The open secret requests of one agent thread, read anew on mount and kept current while mounted, and their answers,
// which are only passed on.
import { useCallback, useEffect, useMemo } from "react"
import { useAreReadsDue } from "@/contexts/FirstPaintContext"
import { useAnnouncedResource } from "@/hooks/useResource"
import {
  answerThreadSecret, approveThreadPasskey, declineThreadSecret, liveThread, observeThreadSocket, threadSecretsResource,
} from "@/lib/client"
import type { OpenSecretRequest, PasskeyApprovalAnswer, ThreadId } from "@/lib/domain/threads"

const NO_REQUESTS: OpenSecretRequest[] = []

export interface ThreadSecrets {
  requests: OpenSecretRequest[]
  /** The last read failed; `requests` keeps the list this view read before. */
  error: string | null
  /** Answer with a `bw://` or `op://` reference or a literal value; rejects with the reason when it is refused. */
  answer: (requestId: string, answer: string) => Promise<void>
  approve: (requestId: string, approval: PasskeyApprovalAnswer) => Promise<void>
  decline: (requestId: string) => Promise<void>
}

export function useThreadSecrets(threadId: ThreadId): ThreadSecrets {
  const resource = threadSecretsResource(threadId)
  const { value, error, readAgain } = useAnnouncedResource(resource)
  // A list read before this view mounted may hold requests answered since
  const listBeforeMount = useMemo(() => resource.get(), [resource])
  const requests = value === listBeforeMount ? NO_REQUESTS : value ?? NO_REQUESTS

  const areReadsDue = useAreReadsDue()
  useEffect(() => {
    if (!areReadsDue) return
    const readIfThisThread = (changedThreadId: ThreadId) => { if (changedThreadId === threadId) void readAgain() }
    const unobserve = observeThreadSocket({
      onSecretsChanged: readIfThisThread,
      // Changes before the subscription were not announced
      onSubscribed: readIfThisThread,
    })
    const release = liveThread(threadId).attach()
    // Another view may hold the thread already, then no subscription follows
    void readAgain()
    return () => {
      release()
      unobserve()
    }
  }, [threadId, readAgain, areReadsDue])

  const answer = useCallback(async (requestId: string, secretAnswer: string) => {
    await answerThreadSecret(threadId, requestId, secretAnswer)
    void readAgain()
  }, [threadId, readAgain])

  const approve = useCallback(async (requestId: string, approval: PasskeyApprovalAnswer) => {
    await approveThreadPasskey(threadId, requestId, approval)
    void readAgain()
  }, [threadId, readAgain])

  const decline = useCallback(async (requestId: string) => {
    await declineThreadSecret(threadId, requestId)
    void readAgain()
  }, [threadId, readAgain])

  return { requests, error, answer, approve, decline }
}
