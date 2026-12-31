// The factory overview's brainstorm with the page of what was opened in it, as the app shows them.
import { useRef, useState } from "react"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import type { DocumentTarget } from "../brainstormDocument"
import { FactoryBrainstorm } from "../FactorySidebar"
import { FactoryItemPage } from "../FactoryItemPage"
import { useBrainstorm } from "../useBrainstorm"

export function BrainstormWithPage({ brainstormRef, origin }: { brainstormRef: BrainstormRef; origin: string | null }) {
  const brainstorm = useBrainstorm(brainstormRef, origin)
  const scrollerRef = useRef<HTMLDivElement>(null)
  const [target, setTarget] = useState<DocumentTarget | null>(null)
  const [decisionId, setDecisionId] = useState<string | null>(null)
  return <>
    <div ref={scrollerRef} data-testid="overview">
      <FactoryBrainstorm repo={brainstormRef.repo} brainstorm={brainstorm} scrollerRef={scrollerRef} onOpenItem={setTarget} selectedId={target?.documentId ?? null}
        revealDecisionId={decisionId} onRevealed={() => setDecisionId(null)} shownOwnerIds={null} onShowAll={() => {}} isShown />
    </div>
    {target && <div data-testid="page">
      <FactoryItemPage key={target.documentId} brainstormRef={brainstormRef} origin={origin} itemId={target.documentId} tab={target.tab} onSelectTab={(tab) => setTarget({ ...target, tab })}
        view="details" onSelectView={() => {}} isShown discussion={null}
        onOpenItem={setTarget} onShowDecision={setDecisionId} />
    </div>}
  </>
}
