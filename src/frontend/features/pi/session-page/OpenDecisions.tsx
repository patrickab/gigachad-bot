// The open decisions of a session, on its overview and in its log. A picked answer waits as a chip in the session's composer.
"use client"

import type { ReactNode } from "react"
import { showContent } from "@/components/ui/snap-view/content"
import { stagedChips, useComposerChips } from "@/features/conversation/composer/composerChips"
import { updateComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { OVERVIEW_TAB } from "@/features/factory/panel/brainstormDocument"
import { useBrainstorm } from "@/features/factory/panel/useBrainstorm"
import { DecisionCard, OpenItems } from "@/features/threads/DecisionCard"
import { choiceIn, withoutAnswer } from "@/features/threads/decisionAnswers"
import { openDecisionsOf } from "@/features/threads/sessionHistory"
import { useRejections } from "@/features/threads/useRejections"
import type { Brainstorm, BrainstormRef } from "@/lib/domain/brainstorm"
import type { SessionDecision, SessionLog } from "@/lib/domain/threads"
import { piDraftKey } from "../composerInput"
import { itemPath } from "../factory/factoryPaths"
import { factoryItemView } from "../factory/snapFactoryView"
import { answerChip, stagedAnswer } from "./sessionLog"

interface TitledRecord { id: string; title?: string; plan_name?: string }

/** A plan has a name where the other records have a title. */
const titleOf = (brainstorm: Brainstorm | null, id: string): string | undefined => {
  const logs: { items: TitledRecord[] }[] = Object.values(brainstorm?.logs ?? {})
  const record = logs.flatMap(({ items }) => items).find((item) => item.id === id)
  return record?.title ?? record?.plan_name
}

/** What waits for the user's answer, nothing without any. */
export function OpenDecisions({ threadId, brainstormRef, log, className }: { threadId: string; brainstormRef: BrainstormRef; log: SessionLog; className?: string }) {
  const { reject, isRejected, errorOf } = useRejections(threadId)
  const open = openDecisionsOf(log).filter((decision) => !isRejected(decision))
  const isLinked = open.some(({ about }) => about)
  const { brainstorm } = useBrainstorm(isLinked ? brainstormRef : null, null)
  if (open.length === 0) return null
  return (
    <section aria-label="Open for you" className={className}>
      <OpenItems>{open.map((decision) => (
        <Decision key={decision.code} decision={decision} threadId={threadId} error={errorOf(decision)} onReject={(dropAnswer) => reject(decision, dropAnswer)}
          link={decision.about && <RecordLink id={decision.about} title={titleOf(brainstorm, decision.about)} brainstormRef={brainstormRef} threadId={threadId} />} />
      ))}</OpenItems>
    </section>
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
  const picked = choiceIn(decision, stagedAnswer(decision, chips)?.text ?? "")
  // A message that was taken back left its answers in the draft as text
  const dropTypedAnswer = () => updateComposerDraft(draftKey, (draft) => withoutAnswer(draft, decision))
  const pick = (choice: string) => {
    dropTypedAnswer()
    // Read anew: a second pick may come before the first one is drawn
    const staged = stagedAnswer(decision, stagedChips(draftKey))
    const answer = answerChip(decision, choice)
    if (staged) remove(staged.id)
    if (staged?.text !== answer.text) stage(answer)
  }
  const dropAnswer = () => {
    dropTypedAnswer()
    const staged = stagedAnswer(decision, stagedChips(draftKey))
    if (staged) remove(staged.id)
  }
  return <DecisionCard decision={decision} picked={picked} onPick={pick} onReject={() => onReject(dropAnswer)} link={link} error={error} />
}

/** The plan, idea or question a decision belongs to; its id until the title is read. */
function RecordLink({ id, title, brainstormRef, threadId }: { id: string; title: string | undefined; brainstormRef: BrainstormRef; threadId: string }) {
  const open = () => showContent(factoryItemView, { path: itemPath({ brainstormRef, threadId }, { documentId: id, tab: OVERVIEW_TAB }), title: title ?? id })
  return <button type="button" onClick={open} className="mt-0.5 block max-w-full truncate text-left text-xs text-ink-faint transition-colors hover:text-ink hover:underline">{id}{title && ` · ${title}`}</button>
}
