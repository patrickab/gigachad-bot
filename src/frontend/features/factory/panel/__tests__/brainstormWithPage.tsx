// The factory's tree with the page of what was opened in it, as the app shows them.
import { useState } from "react"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { FactoryItemPage } from "../FactoryItemPage"
import { FactoryList } from "../FactorySidebar"
import { usePlanPages } from "../usePlanPages"

export function BrainstormWithPage({ brainstormRef, origin }: { brainstormRef: BrainstormRef; origin: string | null }) {
  const pages = usePlanPages(brainstormRef, origin, true)
  const [itemId, setItemId] = useState<string | null>(null)
  return <>
    <div data-testid="overview">
      <FactoryList repo={brainstormRef.repo} pages={pages} origin={origin} onOpenItem={setItemId} selectedId={itemId} shownOwnerIds={null} isShown />
    </div>
    {itemId && <div data-testid="page">
      <FactoryItemPage key={itemId} brainstormRef={brainstormRef} origin={origin} itemId={itemId} isShown discussion={null} onOpenItem={setItemId} />
    </div>}
  </>
}
