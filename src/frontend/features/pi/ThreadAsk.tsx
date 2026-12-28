// A question about a passage and its answer beside it, given by a hidden thread so that the chat stays untouched.
"use client"

import { useEffect, useRef, useState } from "react"
import { AskCard } from "@/components/content/passages/PassageCards"
import type { AskProps, SelectedPassage } from "@/components/content/passages/Passages"
import { deleteThread, interruptThread, liveThread, postSideQuestion, sendToThread, type Transcript } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import { describeError } from "@/lib/utils"
import { sideQuestionText, sideQuestionThread } from "./btw"

function questionText({ document, text, lines, page }: SelectedPassage, question: string): string {
  const place = [page === undefined ? null : `page ${page}`, lines && `lines ${lines.start}-${lines.end}`].filter(Boolean).join(", ")
  const quote = text.split("\n").map((line) => `> ${line}`.trimEnd()).join("\n")
  return `About this passage of ${document.name}${place && ` (${place})`}:\n\n${quote}\n\n${question}`
}

/** An `open` for `ThreadAsk` that forks the chat `threadId` names. */
export const forkOf = (threadId: () => Promise<string>) => () => threadId().then(postSideQuestion)

/** Every question goes to the one thread `open` makes, which is deleted once the card closes. */
export function ThreadAsk({ passage, isHidden, onClose, open }: AskProps & { open: () => Promise<ThreadSummary> }) {
  const [fork, setFork] = useState<ThreadSummary | null>(null)
  const [transcript, setTranscript] = useState<Transcript | undefined>()
  const [asked, setAsked] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)
  const made = useRef<Promise<ThreadSummary> | null>(null)

  useEffect(() => {
    if (!fork) return
    const live = liveThread(fork.threadId)
    const read = () => setTranscript(live.store.get().thread.transcript)
    const releases = [live.attach(), live.store.subscribe(read)]
    return () => releases.forEach((release) => release())
  }, [fork])

  // A failed delete goes unshown: the fork left behind is in no thread list
  const drop = () => {
    made.current?.then((target) => deleteThread(target.threadId)).catch(() => {})
    made.current = null
  }
  useEffect(() => drop, [])

  const ask = async (question: string) => {
    const isFirst = asked.length === 0
    setError(null)
    setAsked([...asked, question])
    try {
      made.current ??= open()
      const target = await made.current
      setFork(target)
      await sendToThread(target.threadId, sideQuestionText(isFirst ? questionText(passage, question) : question), [], "prompt")
      return true
    } catch (reason) {
      if (isFirst) {
        drop()
        setFork(null)
      }
      setError(describeError(reason))
      setAsked(asked)
      return false
    }
  }
  const close = () => {
    drop()
    onClose()
  }

  const thread = fork && sideQuestionThread(fork, transcript, asked[0], error ?? undefined)
  const exchanges = thread ? [thread, ...thread.followUps] : []
  // The transcript lags behind a question just asked: the answer before it must not stand below it
  const current = exchanges[asked.length - 1]
  return (
    <AskCard
      bounds={passage.bounds}
      quote={passage.text}
      isHidden={isHidden}
      onClose={close}
      answer={{
        answer: current?.answer ?? "",
        isStreaming: asked.length > 0 && error === null && (!current || current.status === "streaming"),
        error: error ?? current?.error ?? null,
        ask,
        stop: () => { if (fork) void interruptThread(fork.threadId).catch((reason: unknown) => setError(describeError(reason))) },
      }}
    />
  )
}
