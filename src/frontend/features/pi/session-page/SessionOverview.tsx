// The overview of a session, and what of it waits at the end of its chat. A picked option waits as a chip in the composer.
"use client"

import type { ReactNode } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { showContent } from "@/components/ui/snap-view/content"
import { Spinner } from "@/components/ui/Spinner"
import { useTabActive } from "@/contexts/TabContext"
import { stagedChips, useComposerChips } from "@/features/conversation/composer/composerChips"
import { updateComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { OVERVIEW_TAB } from "@/features/factory/panel/brainstormDocument"
import { useBrainstorm } from "@/features/factory/panel/useBrainstorm"
import { DecisionCard } from "@/features/threads/DecisionCard"
import { withoutAnswer } from "@/features/threads/decisionAnswers"
import { newsOf, openDecisionsOf } from "@/features/threads/sessionHistory"
import { SessionHistory } from "@/features/threads/SessionHistory"
import { useThreadSessionStatus } from "@/features/threads/threadSessions"
import { useBriefings } from "@/features/threads/threadWorkspace"
import { useRejections } from "@/features/threads/useRejections"
import { useElementSize } from "@/hooks/useElementSize"
import type { Brainstorm, BrainstormRef } from "@/lib/domain/brainstorm"
import type { SessionDecision, SessionLog } from "@/lib/domain/threads"
import { piDraftKey } from "../composerInput"
import { itemPath } from "../factory/factoryPaths"
import { factoryItemView } from "../factory/snapFactoryView"
import { answerChip, stagedAnswer } from "./sessionLog"
import { NewsCard, ReportCard, useEnteredAt, useSessionLog } from "./NewsCard"

/** A plan has a name where the other records have a title. */
const titleOf = (brainstorm: Brainstorm | null, id: string): string | undefined => {
  const items: { id: string; title?: string; plan_name?: string }[] = Object.values(brainstorm?.logs ?? {}).flatMap(({ items }) => items)
  const record = items.find((item) => item.id === id)
  return record?.title ?? record?.plan_name
}

/**
 * The first thing a session with a report opens on, in place of its chat: the news, the open decisions, then the history by topic.
 * As wide as the turn cards of the chat's `column`; the composer below is the chat's own, so an answer goes out from here.
 */
export function SessionOverview({ threadId, brainstormRef, column, paddingBottom }: { threadId: string; brainstormRef: BrainstormRef; column: HTMLElement | null; paddingBottom: number | string }) {
  const { width } = useElementSize(column)
  const { value: log, error } = useSessionLog(threadId)
  const { failed } = useThreadSessionStatus(threadId)
  return (
    <div role="region" aria-label="Session overview" className="absolute inset-0 overflow-y-auto pt-14 scrollbar-thin" style={{ paddingBottom }}>
      <div className="mx-auto px-[var(--gc-turn-side-margin)]" style={{ maxWidth: width || undefined }}>
        <ErrorText className="px-10 pb-2">{failed && "The last turn failed"}</ErrorText>
        <ErrorText className="px-10 pb-2">{error}</ErrorText>
        {!log && !error && <Spinner label="Loading the overview" />}
        {log && <NewsCard threadId={threadId} reports={newsOf(log)} />}
        {log && <DecisionsCard threadId={threadId} brainstormRef={brainstormRef} log={log} />}
        {log && <SessionHistory log={log} className="px-10 py-6" />}
      </div>
    </div>
  )
}

/**
 * At the end of the chat, what waits for the user: the open decisions, and the news from while they were elsewhere.
 * A message settles both, so `sentCount`, the messages that went out, has them read anew.
 */
export function WaitingInChat({ threadId, brainstormRef, sentCount }: { threadId: string; brainstormRef: BrainstormRef; sentCount: number }) {
  const isActive = useTabActive()
  const enteredAt = useEnteredAt()
  const report = useBriefings(isActive)?.[threadId]
  if (!report || (report.answeredAt && report.openDecisions === 0)) return null
  return <WaitingCards threadId={threadId} brainstormRef={brainstormRef} newsUntil={enteredAt} sentCount={sentCount} />
}

function WaitingCards({ threadId, brainstormRef, newsUntil, sentCount }: { threadId: string; brainstormRef: BrainstormRef; newsUntil: number; sentCount: number }) {
  const { value: log, error } = useSessionLog(threadId, sentCount)
  const reports = log ? newsOf(log).filter(({ at }) => Date.parse(at) <= newsUntil) : []
  return (
    <div className="flex flex-col gap-4 px-[var(--gc-turn-side-margin)]">
      <ErrorText className="px-10 pb-2">{error}</ErrorText>
      <NewsCard threadId={threadId} reports={reports} />
      {log && <DecisionsCard threadId={threadId} brainstormRef={brainstormRef} log={log} />}
    </div>
  )
}

function DecisionsCard({ threadId, brainstormRef, log }: { threadId: string; brainstormRef: BrainstormRef; log: SessionLog }) {
  const { reject, isRejected, errorOf } = useRejections(threadId)
  const open = openDecisionsOf(log).filter((decision) => !isRejected(decision))
  const isLinked = open.some(({ about }) => about)
  const { brainstorm } = useBrainstorm(isLinked ? brainstormRef : null, null)
  if (open.length === 0) return null
  return (
    <ReportCard label="Decisions">
      {open.map((decision) => (
        <Decision key={decision.code} decision={decision} threadId={threadId} error={errorOf(decision)} onReject={(dropAnswer) => reject(decision, dropAnswer)}
          link={decision.about && <RecordLink id={decision.about} title={titleOf(brainstorm, decision.about)} brainstormRef={brainstormRef} threadId={threadId} />} />
      ))}
    </ReportCard>
  )
}

interface DecisionProps {
  decision: SessionDecision
  threadId: string
  link: ReactNode
  error: string | null
  /** Rejects it, and drops its answer from the draft once that went through. */
  onReject: (dropAnswer: () => void) => void
}

function Decision({ decision, threadId, link, error, onReject }: DecisionProps) {
  const draftKey = piDraftKey(threadId)
  const { chips, stage, remove } = useComposerChips(draftKey)
  const isPicked = (index: number) => stagedAnswer(decision, chips)?.text === answerChip(decision, index).text
  // A message that was taken back left its answers in the draft as text
  const dropTypedAnswer = () => updateComposerDraft(draftKey, (draft) => withoutAnswer(draft, decision))
  const pick = (index: number) => {
    dropTypedAnswer()
    // Read anew: a second pick may come before the first one is drawn
    const staged = stagedAnswer(decision, stagedChips(draftKey))
    const answer = answerChip(decision, index)
    if (staged) remove(staged.id)
    if (staged?.text !== answer.text) stage(answer)
  }
  const dropAnswer = () => {
    dropTypedAnswer()
    const staged = stagedAnswer(decision, stagedChips(draftKey))
    if (staged) remove(staged.id)
  }
  return <DecisionCard decision={decision} isPicked={isPicked} onPick={pick} onReject={() => onReject(dropAnswer)} link={link} error={error} />
}

/** The plan, idea or question a decision belongs to; its id until the title is read. */
function RecordLink({ id, title, brainstormRef, threadId }: { id: string; title: string | undefined; brainstormRef: BrainstormRef; threadId: string }) {
  const open = () => showContent(factoryItemView, { path: itemPath({ brainstormRef, threadId }, { documentId: id, tab: OVERVIEW_TAB }), title: title ?? id })
  return <button type="button" onClick={open} className="mt-0.5 block max-w-full truncate text-left text-xs text-ink-faint transition-colors hover:text-ink hover:underline">{id}{title && ` · ${title}`}</button>
}
