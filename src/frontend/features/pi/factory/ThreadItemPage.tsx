// A factory entry's page (`FactoryItemPage`) as its thread sees it: changes run as the thread's session, and selected text is asked about in a fork of
// the thread or commented on above its composer.
"use client"

import { useMemo } from "react"
import { showContent } from "@/components/ui/snap-view/content"
import type { PlanDiscussion } from "@/features/factory/panel/BrainstormDocument"
import type { DocumentTab, DocumentTarget, DocumentView } from "@/features/factory/panel/brainstormDocument"
import { FactoryGraphPage } from "@/features/factory/panel/FactoryGraphPage"
import { FactoryItemPage } from "@/features/factory/panel/FactoryItemPage"
import { useStore } from "@/hooks/useStore"
import { piDraftKey } from "../composerInput"
import { frontThread } from "../frontThread"
import { forkOf, ThreadAsk } from "../ThreadAsk"
import { useThreadSessionIds } from "../useThreadWork"
import { ALL_PLANS, itemPath, type FactoryItem } from "./factoryPaths"
import { factoryItemView } from "./snapFactoryView"

const NO_IDS: readonly string[] = []

interface ThreadItemPageProps {
  item: FactoryItem
  isShown: boolean
  onSelectTab: (tab: DocumentTab) => void
  onSelectView: (view: DocumentView) => void
  onShowDecision: (decisionId: string) => void
}

function ItemPage({ item, isShown, onSelectTab, onSelectView, onShowDecision, origin, ownIds = NO_IDS, discussion }: ThreadItemPageProps & { origin: string | null; ownIds?: readonly string[]; discussion: PlanDiscussion | null }) {
  const openItem = (target: DocumentTarget, title: string) => void showContent(factoryItemView, { path: itemPath(item, target), title })
  if (item.itemId === ALL_PLANS) return <FactoryGraphPage brainstormRef={item.brainstormRef} origin={origin} ownIds={ownIds} isShown={isShown} onOpenItem={openItem} />
  return (
    <FactoryItemPage brainstormRef={item.brainstormRef} origin={origin} itemId={item.itemId} tab={item.tab} view={item.view} onSelectTab={onSelectTab} onSelectView={onSelectView} isShown={isShown} discussion={discussion}
      onOpenItem={openItem} onShowDecision={onShowDecision} />
  )
}

function OfThread({ threadId, ...props }: ThreadItemPageProps & { threadId: string }) {
  const ownIds = useThreadSessionIds(threadId)
  const discussion = useMemo<PlanDiscussion>(() => ({
    recipient: piDraftKey(threadId),
    renderAsk: (ask) => <ThreadAsk {...ask} open={forkOf(() => Promise.resolve(threadId))} />,
  }), [threadId])
  return <ItemPage {...props} origin={ownIds[0]} ownIds={ownIds} discussion={discussion} />
}

/** Opened from a chat not started yet, it becomes that chat's page once a started one of the repository is in front. */
export function ThreadItemPage(props: ThreadItemPageProps) {
  const { brainstormRef, threadId: openedFrom } = props.item
  const inFront = useStore(frontThread, (thread) => thread?.repo === brainstormRef.repo ? thread.threadId : null)
  const threadId = openedFrom ?? inFront
  return threadId === null ? <ItemPage {...props} origin={null} discussion={null} /> : <OfThread key={threadId} {...props} threadId={threadId} />
}
