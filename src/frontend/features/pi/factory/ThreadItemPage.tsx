// A factory entry's page as its thread sees it: changes run as the thread's session, and selected text is asked about
// in a fork of the thread or commented on above its composer.
"use client"

import { useMemo } from "react"
import type { PlanDiscussion } from "@/features/factory/panel/BrainstormDocument"
import { FactoryItemPage } from "@/features/factory/panel/FactoryItemPage"
import { useStore } from "@/hooks/useStore"
import { piDraftKey } from "../composerInput"
import { frontThread } from "../frontThread"
import { forkOf, ThreadAsk } from "../ThreadAsk"
import { useThreadSessionIds } from "@/features/threads/useThreadWork"
import type { FactoryItem } from "./factoryPaths"
import { openItem } from "./openItem"

interface ThreadItemPageProps {
  item: FactoryItem
  isShown: boolean
}

function ItemPage({ item, ...props }: ThreadItemPageProps & { origin: string | null; discussion: PlanDiscussion | null }) {
  return <FactoryItemPage brainstormRef={item.brainstormRef} itemId={item.itemId} {...props} onOpenItem={(itemId, title) => openItem({ ...item, itemId }, title)} />
}

function OfThread({ threadId, ...props }: ThreadItemPageProps & { threadId: string }) {
  const [origin] = useThreadSessionIds(threadId)
  const discussion = useMemo<PlanDiscussion>(() => ({
    recipient: piDraftKey(threadId),
    renderAsk: (ask) => <ThreadAsk {...ask} open={forkOf(() => Promise.resolve(threadId))} />,
  }), [threadId])
  return <ItemPage {...props} origin={origin} discussion={discussion} />
}

/** Opened from a chat not started yet, it becomes that chat's page once a started one of the repository is in front. */
export function ThreadItemPage(props: ThreadItemPageProps) {
  const { brainstormRef, threadId: openedFrom } = props.item
  const inFront = useStore(frontThread, (thread) => thread?.repo === brainstormRef.repo ? thread.threadId : null)
  const threadId = openedFrom ?? inFront
  return threadId === null ? <ItemPage {...props} origin={null} discussion={null} /> : <OfThread key={threadId} {...props} threadId={threadId} />
}
