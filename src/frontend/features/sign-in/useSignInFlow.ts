// One sign-in from its start to its end, polled about once a second; leaving it cancels the flow.
"use client"

import { useEffect, useEffectEvent, useState } from "react"
import { answerSignIn, ApiError, cancelSignIn, fetchSignIn, startSignIn, type LoginMethod, type SignInFlow } from "@/lib/client"
import { describeError } from "@/lib/utils"

const POLL_INTERVAL_MS = 1_000
const MAX_FAILED_READS_IN_A_ROW = 5

/** Also resolves when `signal` aborts. */
function pollPause(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, POLL_INTERVAL_MS)
    signal.addEventListener("abort", () => { clearTimeout(timer); resolve() }, { once: true })
  })
}

/** Rejects once `signal` aborts or the flow cannot be read. */
async function followToEnd(flow: SignInFlow, signal: AbortSignal, onRunning: (flow: SignInFlow) => void): Promise<SignInFlow> {
  let current = flow
  let failedReads = 0
  while (current.state === "running") {
    signal.throwIfAborted()
    onRunning(current)
    await pollPause(signal)
    try {
      current = await fetchSignIn(flow.id, signal)
      failedReads = 0
    } catch (cause) {
      // Retried, so that a backend's reload does not cancel a sign-in under way elsewhere
      failedReads += 1
      const isForgotten = cause instanceof ApiError && cause.status === 404
      if (isForgotten || failedReads === MAX_FAILED_READS_IN_A_ROW) throw cause
    }
  }
  return current
}

async function cancelToEnd(flow: string): Promise<SignInFlow> {
  await cancelSignIn(flow)
  return fetchSignIn(flow)
}

/** Starts once `method` is given. `onDone` fires once the login is stored. */
export function useSignInFlow(login: string, method: LoginMethod | undefined, onDone: () => void) {
  const [attempt, setAttempt] = useState(0)
  const [flow, setFlow] = useState<SignInFlow | null>(null)
  const [answeredQuestion, setAnsweredQuestion] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const reportDone = useEffectEvent(onDone)

  useEffect(() => {
    if (!method) return
    const leaving = new AbortController()

    const signIn = async () => {
      const started = await startSignIn(login, method)
      // A flow cancelled at the last moment can be done all the same, so its end is read after the cancel
      const ended = await followToEnd(started, leaving.signal, setFlow)
        .catch((cause: unknown) => cancelToEnd(started.id).catch(() => { throw cause }))
      if (ended.state !== "done") throw new Error(ended.error ?? "The sign-in was cancelled")
      reportDone()
    }
    signIn().catch((cause: unknown) => {
      if (leaving.signal.aborted) return
      setFlow(null)
      setError(describeError(cause))
    })
    return () => leaving.abort()
  }, [login, method, attempt])

  const answer = async (question: string, value: string) => {
    if (!flow) return
    setAnsweredQuestion(question)
    setError(null)
    try {
      await answerSignIn(flow.id, question, value)
    } catch (cause) {
      const isAlreadyClosed = cause instanceof ApiError && cause.status === 409
      if (isAlreadyClosed) return
      setAnsweredQuestion(null)
      setError(describeError(cause))
    }
  }

  const startAgain = () => {
    setError(null)
    setAttempt((current) => current + 1)
  }

  // A read sent before the answer still holds the answered question
  const question = flow?.question?.id === answeredQuestion ? null : flow?.question ?? null
  return { flow, question, error, answer, startAgain }
}
