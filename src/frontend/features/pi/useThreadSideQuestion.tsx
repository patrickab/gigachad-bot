// `/btw` side questions on an agent thread (contracts pi-tab-threads, thread-tab-parts), shown in `BtwTab` as on a Pi session.
// - A question forks the thread at its latest checkpoint (`postSideQuestion`, hidden from every thread list), then goes to
//   the fork with `sideQuestionText`; the thread itself is untouched. Follow-ups go to the same fork
// - The panel's state is the forks' transcripts (`btw.ts` `sideQuestionThread`), each held live through `liveThread`; the
//   forks are re-read from the backend per thread, so the panel survives a reload
// - Cancel interrupts the fork, dismiss deletes it; a failed action shows as the side question's error
// - `tab-wiring` passes `onSideQuestion` and `panel` (into `aside`) to `ThreadView`
"use client"

import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { useOpenFile } from "@/features/editor/FilePanel"
import { liveThread } from "@/features/threads/liveThread"
import type { ThreadSummary, Transcript } from "@/features/threads/types"
import { useThreadSelector } from "@/features/threads/useThread"
import { deleteThread, fetchSideQuestions, interruptThread, postSideQuestion, sendToThread } from "@/lib/backend/api"
import { BtwTab, type BtwActions } from "./BtwPanel"
import { parseSideQuestion, sideQuestionText, sideQuestionThread, type BtwThread } from "./btw"

export interface ThreadSideQuestion {
  /** Takes a `/btw <question>` composer text; any other text is ignored. */
  onSideQuestion: (text: string) => void
  /** The side-question tab of the file panel, null while there is none. */
  panel: ReactNode | null
}

/**
 * What only this view knows: per fork the question just asked (shown until the fork's transcript holds it) and why its
 * last action failed, plus the questions whose fork could not be made (shown as failed until dismissed).
 */
interface LocalState { askedQuestions: Record<string, string>; failures: Record<string, string>; failedAsks: BtwThread[] }

const NO_FORKS: ThreadSummary[] = []
const NO_LOCAL_STATE: LocalState = { askedQuestions: {}, failures: {}, failedAsks: [] }
/** Marks the id of a question whose fork could not be made: it has no thread to delete. */
const FAILED_ASK_PREFIX = "failed-ask:"
const selectCwd = (state: { summary: ThreadSummary | null }) => state.summary?.cwd ?? null

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason)
}

/** The transcripts of `threadIds`, each held live while mounted. */
function useTranscripts(threadIds: readonly string[]): ReadonlyMap<string, Transcript> {
  const [transcripts, setTranscripts] = useState<ReadonlyMap<string, Transcript>>(new Map())
  useEffect(() => {
    const lives = threadIds.map((threadId) => [threadId, liveThread(threadId)] as const)
    const read = () => setTranscripts(new Map(lives.map(([threadId, live]) => [threadId, live.store.get().thread.transcript])))
    const releases = lives.flatMap(([, live]) => [live.attach(), live.store.subscribe(read)])
    read()
    return () => releases.forEach((release) => release())
  }, [threadIds])
  return transcripts
}

export function useThreadSideQuestion(threadId: string): ThreadSideQuestion {
  // Keyed by thread: after a thread switch the previous thread's forks are not shown while the new ones are read
  const [read, setRead] = useState<{ threadId: string; forks: ThreadSummary[] }>({ threadId, forks: [] })
  const [local, setLocal] = useState<LocalState>(NO_LOCAL_STATE)
  const forks = read.threadId === threadId ? read.forks : NO_FORKS
  const forkIds = useMemo(() => forks.map((fork) => fork.threadId), [forks])
  const transcripts = useTranscripts(forkIds)
  const cwd = useThreadSelector(threadId, selectCwd)
  const openFile = useOpenFile()

  useEffect(() => {
    const controller = new AbortController()
    fetchSideQuestions(threadId, controller.signal).then(
      (listed) => setRead({ threadId, forks: listed }),
      // An unreadable list leaves the earlier side questions out; a new question still works
      () => {},
    )
    return () => controller.abort()
  }, [threadId])

  const setFailure = useCallback((forkId: string, reason: unknown) => {
    setLocal((previous) => ({ ...previous, failures: { ...previous.failures, [forkId]: messageOf(reason) } }))
  }, [])

  const send = useCallback((forkId: string, question: string) => {
    setLocal((previous) => ({
      ...previous, failures: Object.fromEntries(Object.entries(previous.failures).filter(([failedForkId]) => failedForkId !== forkId)),
    }))
    sendToThread(forkId, sideQuestionText(question), [], "prompt").catch((reason: unknown) => setFailure(forkId, reason))
  }, [setFailure])

  const onSideQuestion = useCallback((text: string) => {
    const question = parseSideQuestion(text)
    if (question === null) return
    postSideQuestion(threadId).then(
      (fork) => {
        setRead((previous) => ({ threadId, forks: [...(previous.threadId === threadId ? previous.forks : []), fork] }))
        setLocal((previous) => ({ ...previous, askedQuestions: { ...previous.askedQuestions, [fork.threadId]: question } }))
        send(fork.threadId, question)
      },
      (reason: unknown) => {
        const createdAt = new Date().toISOString()
        const failedAsk: BtwThread = {
          id: `${FAILED_ASK_PREFIX}${createdAt}`, question, answer: "", status: "error", error: messageOf(reason), followUps: [], createdAt,
        }
        setLocal((previous) => ({ ...previous, failedAsks: [...previous.failedAsks, failedAsk] }))
      },
    )
  }, [threadId, send])

  const actions = useMemo<BtwActions>(() => ({
    followUp: send,
    cancel: (forkId) => void interruptThread(forkId).catch((reason: unknown) => setFailure(forkId, reason)),
    dismiss: (id) => {
      if (id.startsWith(FAILED_ASK_PREFIX)) {
        setLocal((previous) => ({ ...previous, failedAsks: previous.failedAsks.filter((failedAsk) => failedAsk.id !== id) }))
        return
      }
      deleteThread(id).then(
        () => setRead((previous) => ({ ...previous, forks: previous.forks.filter((fork) => fork.threadId !== id) })),
        (reason: unknown) => setFailure(id, reason),
      )
    },
  }), [send, setFailure])

  const forkThreads = forks
    .map((fork) => sideQuestionThread(fork, transcripts.get(fork.threadId), local.askedQuestions[fork.threadId], local.failures[fork.threadId]))
    .filter((thread): thread is BtwThread => thread !== null)
  const threads = [...forkThreads, ...local.failedAsks].sort((first, second) => first.createdAt.localeCompare(second.createdAt))
  const fileLinks = useMemo<FileLinks | undefined>(() => (cwd === null ? undefined : { base: cwd, open: openFile }), [cwd, openFile])
  const panel = threads.length > 0 ? <BtwTab threads={threads} actions={actions} fileLinks={fileLinks} /> : null
  return { onSideQuestion, panel }
}
