// Where a workbench's parts lie: chat and rendered pane share the center and the left sidebar, the editor opens in the right panel.
// - A file opens on its chat with the rendered pane beside it
// - With the rendered pane in the center the editor joins it there: both sidebars pushed together end up the same way
"use client"

import { useMemo, useState } from "react"
import { flushSync } from "react-dom"
import { centerNeeds, isGliding, MIN_CONTENT_PX, MIN_PANEL_PX } from "@/components/ui/center"
import { SIDE_CARD_INSET_PX } from "@/components/ui/SidePanel"
import { useStore } from "@/hooks/useStore"
import { createStore, type Store } from "@/lib/store"
import { prefersReducedMotion } from "@/lib/utils"

export type DocumentPart = "editor" | "render"
export type WorkbenchPart = DocumentPart | "chat"
/** What the center shows. The other one lies in the left sidebar. */
export type CenterView = "chat" | "render"

export interface Arrangement {
  center: CenterView
  /** Beside the chat the editor lies in the right panel. A document in the center is joined with it to one surface. */
  isEditorOpen: boolean
  /** Whether the left sidebar should show its part. `request` counts up with each new wish, the user may have changed it since. */
  sidebar: { isOpen: boolean; request: number }
}

export const FIRST_ARRANGEMENT: Arrangement = { center: "chat", isEditorOpen: false, sidebar: { isOpen: true, request: 0 } }

/** Browsers round widths apart. */
const ROUNDING_PX = 4
/** What the document in the left sidebar leaves free for the editor besides the chat. */
export function reservedForEditor(isEditorOpen: boolean): number {
  return isEditorOpen ? MIN_PANEL_PX + SIDE_CARD_INSET_PX.side + ROUNDING_PX : 0
}

function hasRoomBesideDocument(isEditorOpen: boolean): boolean {
  return window.innerWidth - SIDE_CARD_INSET_PX.side - centerNeeds.get() - reservedForEditor(isEditorOpen) >= MIN_CONTENT_PX
}

export function isJoined({ center, isEditorOpen }: Arrangement): boolean {
  return center === "render" && isEditorOpen
}

export function withSidebar(isOpen: boolean, from: Arrangement): Arrangement {
  return { ...from, sidebar: { isOpen, request: from.sidebar.request + 1 } }
}

/** The document, and the editor if it is open, on all the room there is. The chat waits in the closed sidebar. */
export function withoutChat(from: Arrangement): Arrangement {
  return withSidebar(false, { ...from, center: "render" })
}

/** `view` in the center, and beside it what there is room for. */
export function centered(view: CenterView, from: Arrangement): Arrangement {
  if (view === "render") return withSidebar(!from.isEditorOpen, { ...from, center: view })
  const isEditorOpen = from.isEditorOpen && hasRoomBesideDocument(true)
  return withSidebar(hasRoomBesideDocument(isEditorOpen), { ...from, center: view, isEditorOpen })
}

export function swapped(from: Arrangement): Arrangement {
  return centered(from.center === "chat" ? "render" : "chat", from)
}

/** Without room for the editor beside chat and document, it joins the document. */
export function withEditor(isEditorOpen: boolean, from: Arrangement): Arrangement {
  if (from.isEditorOpen === isEditorOpen) return from
  const changed = { ...from, isEditorOpen }
  return isEditorOpen && from.center === "chat" && !hasRoomBesideDocument(true) ? withoutChat(changed) : changed
}

/** `part` in view, where it lies. */
export function revealed(part: WorkbenchPart, from: Arrangement): Arrangement {
  if (part === "editor") return withEditor(true, from)
  return from.center === part ? from : withSidebar(true, from)
}

let latestGlide: ViewTransition | null = null

/** Run `update` and let the parts glide to their new places. A glide that is still running is cut short. */
function glide(update: () => void) {
  if (!document.startViewTransition || prefersReducedMotion()) return update()
  const name = () => {
    const parts = [...document.querySelectorAll<HTMLElement>("[data-workbench-part]")]
    parts.forEach((part) => { part.style.viewTransitionName = part.checkVisibility() && !part.closest("[inert]") ? `workbench-${part.dataset.workbenchPart}` : "" })
    return parts
  }
  name()
  const transition = document.startViewTransition(async () => {
    isGliding.set(true)
    flushSync(update)
    // The side panel takes its new content in an effect of its own
    await new Promise((resolve) => setTimeout(resolve))
    name()
  })
  latestGlide = transition
  // Rejects when another transition cuts this one short
  void transition.ready.catch(() => {})
  void transition.finished.catch(() => {}).then(() => {
    // The names are those of the glide that cut this one short
    if (latestGlide !== transition) return
    isGliding.set(false)
    document.querySelectorAll<HTMLElement>("[data-workbench-part]").forEach((part) => { part.style.viewTransitionName = "" })
  })
}

export interface WorkbenchPlaces {
  arrangement: Arrangement
  /** Rearrange the parts, animated when the center changes. */
  arrange: (next: (from: Arrangement) => Arrangement) => void
}

function createPlaces(): { shown: Store<Arrangement>; arrange: WorkbenchPlaces["arrange"] } {
  const shown = createStore(FIRST_ARRANGEMENT)
  // Ahead of `shown` while a glide starts, so a second change goes on from the first
  let latest = FIRST_ARRANGEMENT
  const arrange: WorkbenchPlaces["arrange"] = (next) => {
    const before = latest
    latest = next(before)
    if (latest === before) return
    const showLatest = () => shown.set(latest)
    if (latest.center === before.center && isJoined(latest) === isJoined(before)) showLatest()
    else glide(showLatest)
  }
  return { shown, arrange }
}

/** The places of the document `documentKey` names. Another document, and one opened again after null, starts from `FIRST_ARRANGEMENT`. */
export function useWorkbenchPlaces(documentKey: string | null): WorkbenchPlaces {
  const [held, setHeld] = useState(() => ({ documentKey, places: createPlaces() }))
  if (held.documentKey !== documentKey) setHeld({ documentKey, places: createPlaces() })
  const { shown, arrange } = held.places
  const arrangement = useStore(shown)
  return useMemo(() => ({ arrangement, arrange }), [arrangement, arrange])
}
