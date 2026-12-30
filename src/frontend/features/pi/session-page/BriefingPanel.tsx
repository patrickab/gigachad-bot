// What an unfolded briefing shows, looking like an answer of the chat: the newest report and the open decisions. A picked option waits as a chip in the composer.
"use client"

import type { ReactNode } from "react"
import { TurnCard, TurnSurface } from "@gigachad/chat-ui"
import { History } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_ICON_CLASS } from "@/components/ui/Library"
import { showContent } from "@/components/ui/snap-view/content"
import { Spinner } from "@/components/ui/Spinner"
import { useTabActive } from "@/contexts/TabContext"
import { useComposerChips } from "@/features/conversation/composer/composerChips"
import { updateComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { OVERVIEW_TAB } from "@/features/factory/panel/brainstormDocument"
import { useBrainstorm } from "@/features/factory/panel/useBrainstorm"
import { DecisionCard } from "@/features/threads/DecisionCard"
import { withoutAnswer } from "@/features/threads/decisionAnswers"
import { useSessionRows } from "@/features/threads/threadSessions"
import { useRefreshed } from "@/hooks/useRefreshed"
import { fetchSessionLog } from "@/lib/client"
import type { Brainstorm, BrainstormRef } from "@/lib/domain/brainstorm"
import type { SessionDecision } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { piDraftKey } from "../composerInput"
import { itemPath } from "../factory/factoryPaths"
import { factoryItemView } from "../factory/snapFactoryView"
import { answerChip, stagedAnswer } from "./sessionLog"
import { showSessionLog } from "./snapSessionLog"

const REFRESH_MS = 3_000

/** A plan has a name where the other records have a title. */
const titleOf = (brainstorm: Brainstorm | null, id: string): string | undefined => {
  const items: { id: string; title?: string; plan_name?: string }[] = Object.values(brainstorm?.logs ?? {}).flatMap(({ items }) => items)
  const record = items.find((item) => item.id === id)
  return record?.title ?? record?.plan_name
}

export function BriefingPanel({ threadId, brainstormRef }: { threadId: string; brainstormRef: BrainstormRef }) {
  const { rows } = useSessionRows()
  const row = rows.find(({ key }) => key === threadId)
  const { value: log, error } = useRefreshed(threadId, (signal) => fetchSessionLog(threadId, signal), { intervalMs: REFRESH_MS, active: useTabActive(), fallback: "Could not read the briefing" })
  const open = log?.decisions.filter(({ answeredAt }) => !answeredAt) ?? []
  const isLinked = open.some(({ about }) => about)
  const { brainstorm } = useBrainstorm(isLinked ? brainstormRef : null, null)
  const latest = log?.entries.at(0)
  return (
    <section aria-label="Briefing" className="pointer-events-auto [&_.gc-turn]:m-0! [&_.gc-turn-surface]:mt-(--gc-turn-inset-margin)!">
      <TurnCard expanded>
        <TurnSurface>
          {/* Off the edge, so the round corners do not cut its scrollbar */}
          <div className="my-3.5 mr-1.5 max-h-[55vh] overflow-y-auto pl-(--gc-turn-pad) pr-4.5">
            <ErrorText>{error}</ErrorText>
            {!log && !error && <Spinner label="Loading the briefing" />}
            {latest && (
              <div className="flex items-start justify-between gap-3">
                <h2 className="gc-markdown text-pretty font-semibold">{latest.status}</h2>
                {row && <IconButton icon={History} label="Session log" className={cn(LIBRARY_ICON_CLASS, "-mr-1 -mt-1 shrink-0")} onClick={() => showSessionLog(row)} />}
              </div>
            )}
            {latest?.done && <div className="mt-1"><LaTeXMarkdown content={latest.done} /></div>}
            {open.map((decision) => (
              <Decision key={decision.code} decision={decision} threadId={threadId}
                link={decision.about && <RecordLink id={decision.about} title={titleOf(brainstorm, decision.about)} brainstormRef={brainstormRef} threadId={threadId} />} />
            ))}
          </div>
        </TurnSurface>
      </TurnCard>
    </section>
  )
}

function Decision({ decision, threadId, link }: { decision: SessionDecision; threadId: string; link: ReactNode }) {
  const draftKey = piDraftKey(threadId)
  const { chips, stage, remove } = useComposerChips(draftKey)
  const staged = stagedAnswer(decision, chips)
  const isPicked = (index: number) => staged?.text === answerChip(decision, index).text
  const pick = (index: number) => {
    // A message that was taken back left its answers in the draft as text
    updateComposerDraft(draftKey, (draft) => withoutAnswer(draft, decision))
    if (staged) remove(staged.id)
    if (!isPicked(index)) stage(answerChip(decision, index))
  }
  return <DecisionCard decision={decision} isPicked={isPicked} onPick={pick} link={link} />
}

/** The plan, idea or question a decision belongs to; its id until the title is read. */
function RecordLink({ id, title, brainstormRef, threadId }: { id: string; title: string | undefined; brainstormRef: BrainstormRef; threadId: string }) {
  const open = () => showContent(factoryItemView, { path: itemPath({ brainstormRef, threadId }, { documentId: id, tab: OVERVIEW_TAB }), title: title ?? id })
  return <button type="button" onClick={open} className="mt-0.5 block max-w-full truncate text-left text-xs text-ink-faint transition-colors hover:text-ink hover:underline">{id}{title && ` · ${title}`}</button>
}
