// The one selection of the factory's tree and graph: the entry whose page is open.
"use client"

import { showContent, useFrontContent } from "@/components/ui/snap-view/content"
import { AGENT_VIEW } from "@/features/factory/panel/agentWindow"
import { itemPath, parseItemPath, type FactoryItem } from "./factoryPaths"
import { factoryItemView } from "./snapFactoryView"

const PAGE_KINDS = [factoryItemView.kind, AGENT_VIEW.kind]

/** The id of the record or node whose page, or whose agent's page, is in front. */
export function useOpenItemId(): string | null {
  const page = useFrontContent(PAGE_KINDS)
  if (page === null) return null
  return page.kind === AGENT_VIEW.kind ? page.path.slice(page.path.indexOf(":") + 1) : parseItemPath(page.path).itemId
}

export const openItem = (item: FactoryItem, title: string) => void showContent(factoryItemView, { path: itemPath(item), title })
