// The store's tabs Agents, Skills and Connectors, which share one search and detail view.
"use client"

import { Bot, Plug, Sparkles } from "lucide-react"
import { fetchStoreItems, type StoreItemKind } from "@/lib/client"
import { AddConnector } from "./AddConnector"
import { defineStoreTab, type StoreFilter, type StorePage, type StoreRequest, type StoreTab } from "./defineStoreTab"
import { LibraryDetail, OWN_CATALOGUE, toLibraryEntry, type LibraryEntry } from "./LibraryDetail"

// The first filter sends no `source`, so a new catalogue shows there by itself; the MCP registry is never part of it
const EVERYTHING = "everything"
const INSTALLED: StoreFilter = { value: "installed", label: "Installed" }

async function searchLibrary(kind: StoreItemKind, { query, filter, cursor, signal }: StoreRequest): Promise<StorePage<LibraryEntry>> {
  const source = filter === EVERYTHING ? undefined : filter
  const { items, nextCursor, notice } = await fetchStoreItems({ kind, source, query: query || undefined, cursor }, signal)
  return { entries: items.map(toLibraryEntry), nextCursor, notice: notice ?? undefined }
}

function libraryTab(kind: StoreItemKind, tab: Pick<StoreTab<LibraryEntry>, "id" | "label" | "icon" | "filters" | "Action">): StoreTab {
  return defineStoreTab<LibraryEntry>({ ...tab, search: (request) => searchLibrary(kind, request), Detail: LibraryDetail })
}

export const AGENTS_TAB = libraryTab("agent", {
  id: "agents",
  label: "Agents",
  icon: Bot,
  filters: [
    { value: EVERYTHING, label: "All sources" },
    INSTALLED,
    { value: OWN_CATALOGUE, label: "Your own" },
    { value: "claude-plugins-official", label: "Official Claude plugins" },
    { value: "knowledge-work-plugins", label: "Knowledge work plugins" },
    { value: "wshobson-agents", label: "wshobson/agents" },
  ],
})

export const SKILLS_TAB = libraryTab("skill", {
  id: "skills",
  label: "Skills",
  icon: Sparkles,
  filters: [
    { value: EVERYTHING, label: "All sources" },
    INSTALLED,
    { value: "anthropic-skills", label: "Anthropic skills" },
    { value: "knowledge-work-plugins", label: "Knowledge work plugins" },
  ],
})

export const CONNECTORS_TAB = libraryTab("connector", {
  id: "connectors",
  label: "Connectors",
  icon: Plug,
  filters: [
    { value: EVERYTHING, label: "Hand-picked and installed" },
    INSTALLED,
    { value: "mcp-registry", label: "MCP registry", note: "Not curated: anyone can publish here. Check a server before you install it." },
  ],
  Action: AddConnector,
})
