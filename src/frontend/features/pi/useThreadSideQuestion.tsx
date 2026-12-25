// `/btw` side questions on an agent thread (contracts pi-tab-threads, thread-tab-parts), shown in `BtwTab` as on a Pi session.
// - A question forks the thread at its latest checkpoint (`postSideQuestion`, hidden from every thread list), then goes to
//   the fork with `sideQuestionText` and the images attached to it; the thread itself is untouched. Follow-ups go to the same fork
// - The panel's state is the forks' transcripts (`btw.ts` `sideQuestionThread`), each held live through `liveThread`; the
//   forks are re-read from the backend per thread, so the panel survives a reload
// - Cancel interrupts the fork, dismiss deletes it; a failed action shows as the side question's error
// - A question that does not reach its fork rejects `onSideQuestion`, so the composer takes the message back; the panel does not
//   list it, and a fork already made is deleted: the resend makes its own
// - `tab-wiring` passes `onSideQuestion` and `panel` (into `aside`) to `ThreadView`
"use client"

import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { useOpenFile, useFreePanelFront } from "@/features/editor/FilePanel"
import {
  liveThread, type OutgoingImage, type ThreadSummary, type Transcript, deleteThread, fetchSideQuestions, interruptThread,
  postSideQuestion, sendToThread,
} from "@/lib/client"
import { useThreadSelector } from "@/features/threads/useThread"
import { BtwTab, type BtwActions } from "./BtwPanel"
import { parseSideQuestion, sideQuestionText, sideQuestionThread, type BtwThread } from "./btw"
import { describeError } from "@/lib/utils"

export interface ThreadSideQuestion {
  /** Takes a `/btw <question>` composer text and its images, any other text is ignored; rejects when the question did not reach its fork. */
  onSideQuestion: (text: string, images: OutgoingImage[]) => Promise<void>
  /** The side-question tab of the file panel, null while there is none. */
  panel: ReactNode | null
}

/** What only this view knows: per fork the question just asked (shown until the fork's transcript holds it) and why its last action failed. */
interface LocalState { askedQuestions: Record<string, string>; failures: Record<string, string> }

const NO_FORKS: ThreadSummary[] = []
const NO_LOCAL_STATE: LocalState = { askedQuestions: {}, failures: {} }
const selectCwd = (state: { summary: ThreadSummary | null }) => state.summary?.cwd ?? null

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
  const freePanelFront = useFreePanelFront()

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
    setLocal((previous) => ({ ...previous, failures: { ...previous.failures, [forkId]: describeError(reason) } }))
  }, [])

  const removeFork = useCallback((forkId: string) => {
    setRead((previous) => ({ ...previous, forks: previous.forks.filter((fork) => fork.threadId !== forkId) }))
  }, [])

  const followUp = useCallback((forkId: string, question: string) => {
    setLocal((previous) => ({
      ...previous, failures: Object.fromEntries(Object.entries(previous.failures).filter(([failedForkId]) => failedForkId !== forkId)),
    }))
    sendToThread(forkId, sideQuestionText(question), [], "prompt").catch((reason: unknown) => setFailure(forkId, reason))
  }, [setFailure])

  const onSideQuestion = useCallback(async (text: string, images: OutgoingImage[]) => {
    const question = parseSideQuestion(text)
    if (question === null) return
    const fork = await postSideQuestion(threadId)
    setRead((previous) => ({ threadId, forks: [...(previous.threadId === threadId ? previous.forks : []), fork] }))
    setLocal((previous) => ({ ...previous, askedQuestions: { ...previous.askedQuestions, [fork.threadId]: question } }))
    freePanelFront()
    try {
      await sendToThread(fork.threadId, sideQuestionText(question), images, "prompt")
    } catch (reason) {
      removeFork(fork.threadId)
      // Best effort: a fork left behind is in no list and shows nothing without a question
      deleteThread(fork.threadId).catch(() => {})
      throw reason
    }
  }, [threadId, removeFork, freePanelFront])

  const actions = useMemo<BtwActions>(() => ({
    followUp,
    cancel: (forkId) => void interruptThread(forkId).catch((reason: unknown) => setFailure(forkId, reason)),
    dismiss: (forkId) => void deleteThread(forkId).then(() => removeFork(forkId), (reason: unknown) => setFailure(forkId, reason)),
  }), [followUp, removeFork, setFailure])

  const threads = forks
    .map((fork) => sideQuestionThread(fork, transcripts.get(fork.threadId), local.askedQuestions[fork.threadId], local.failures[fork.threadId]))
    .filter((thread): thread is BtwThread => thread !== null)
    .sort((first, second) => first.createdAt.localeCompare(second.createdAt))
  const fileLinks = useMemo<FileLinks | undefined>(() => (cwd === null ? undefined : { base: cwd, open: openFile }), [cwd, openFile])
  const panel = threads.length > 0 ? <BtwTab threads={threads} actions={actions} fileLinks={fileLinks} /> : null
  return { onSideQuestion, panel }
}
