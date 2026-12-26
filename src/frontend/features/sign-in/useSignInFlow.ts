// One sign-in from its start to its end, followed by asking the backend about once a second (contract sign-in).
// - Leaving it (closing the dialog) cancels the running flow, also one whose start is not answered yet
// - A read that fails is tried again, so that a backend's reload does not cancel a sign-in under way elsewhere
// - A flow cancelled at the last moment can be done all the same: its login is stored, so `onDone` fires then too
// - Trap: a read sent before an answer still holds the answered question, so that one is hidden by its id
"use client"

import { useEffect, useEffectEvent, useState } from "react"
import { answerSignIn, ApiError, cancelSignIn, fetchSignIn, startSignIn, type LoginMethod, type SignInFlow } from "@/lib/client"
import { describeError } from "@/lib/utils"

const POLL_INTERVAL_MS = 1_000
const MAX_FAILED_READS_IN_A_ROW = 5

/** Resolves after the poll interval, at once when `signal` aborts. */
function pollPause(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, POLL_INTERVAL_MS)
    signal.addEventListener("abort", () => { clearTimeout(timer); resolve() }, { once: true })
  })
}

/** Read `flow` until it has ended, handing every running state to `onRunning`. Rejects once `signal` aborts or the flow cannot be read. */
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
      failedReads += 1
      const isForgotten = cause instanceof ApiError && cause.status === 404
      if (isForgotten || failedReads === MAX_FAILED_READS_IN_A_ROW) throw cause
    }
  }
  return current
}

/** Cancel `flow` and read how it ended. */
async function cancelToEnd(flow: string): Promise<SignInFlow> {
  await cancelSignIn(flow)
  return fetchSignIn(flow)
}

/** Sign in to `login` by `method`, from the moment there is one. `onDone` fires once the login is stored. */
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

  const question = flow?.question?.id === answeredQuestion ? null : flow?.question ?? null
  return { flow, question, error, answer, startAgain }
}
