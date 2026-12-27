// The factory overview's brainstorm with the page of what was opened in it, as the app shows them: the list at the left, one page at the right.
import { useRef, useState, type ComponentProps } from "react"
import type { DocumentTarget } from "../brainstormDocument"
import { FactoryBrainstorm } from "../FactorySidebar"
import { FactoryItemPage } from "../FactoryItemPage"

export function BrainstormWithPage(props: Omit<ComponentProps<typeof FactoryBrainstorm>, "scrollerRef" | "onOpenItem" | "selectedId" | "revealDecisionId" | "onRevealed">) {
  const scrollerRef = useRef<HTMLDivElement>(null)
  const [target, setTarget] = useState<DocumentTarget | null>(null)
  const [decisionId, setDecisionId] = useState<string | null>(null)
  return <>
    <div ref={scrollerRef} data-testid="overview">
      <FactoryBrainstorm {...props} scrollerRef={scrollerRef} onOpenItem={setTarget} selectedId={target?.documentId} revealDecisionId={decisionId} onRevealed={() => setDecisionId(null)} />
    </div>
    {target && <div data-testid="page">
      <FactoryItemPage key={target.documentId} brainstormRef={props.brainstormRef} origin={props.origin} itemId={target.documentId} tab={target.tab} onSelectTab={(tab) => setTarget({ ...target, tab })}
        onOpenItem={setTarget} onShowDecision={setDecisionId} />
    </div>}
  </>
}
