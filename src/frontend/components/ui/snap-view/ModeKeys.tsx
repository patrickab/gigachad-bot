// The keyboard of the modes: Alt and a letter enters or leaves one, arrows walk its list, Escape steps out.
"use client"

import { useRef } from "react"
import { keyScopeOf } from "@/contexts/KeyScope"
import { useEventListener } from "@/hooks/useEventListener"
import { isAltOnly, isEditableTarget, isKeyOwnedByTarget } from "@/lib/utils"
import { uncoverCenter } from "../center"
import { frontTab, stepOutOfTab } from "./content"
import { sidebarToolKinds } from "./defineSnapView"
import { closeView, openViews } from "./openViews"
import { closePagesOverCompanion, leaveMode, toggleMode, useShownModeKind } from "./sidebarTools"
import { NAVIGATOR_ATTRIBUTE } from "./SidebarView"

const ENTRY_SELECTOR = "button, a[href], [role=button], [role=treeitem]"

/** Whether `target` lies in a floating window, whose Escape is its own. */
export function isInWindow(target: EventTarget | null): boolean {
  const box = keyScopeOf(target)
  const name = box instanceof HTMLElement ? box.dataset.keyScope : undefined
  return box !== null && (openViews.get().find((view) => view.id === name)?.dockedIn ?? null) === null
}

function closeStage(): boolean {
  const stage = openViews.get().find((view) => view.isStage && view.dockedIn === frontTab.get())
  if (stage) closeView(stage.id)
  return stage !== undefined
}

function leaveTabItem(): boolean {
  const stepOut = stepOutOfTab.get()
  stepOut?.()
  return stepOut !== null
}

function focusEntry(navigator: Element, step: 1 | -1) {
  const entries = [...navigator.querySelectorAll<HTMLElement>(ENTRY_SELECTOR)].filter((entry) => entry.tabIndex >= 0 && entry.checkVisibility())
  const current = entries.indexOf(document.activeElement as HTMLElement)
  const next = current === -1 && step === -1 ? entries.at(-1) : entries[Math.min(current + step, entries.length - 1)]
  next?.focus()
}

/** `repoInFront` names the checkout of the project in front when no session tells it. */
export function ModeKeys({ isEnabled, repoInFront }: { isEnabled: boolean; repoInFront: () => string | null }) {
  const isModeOpen = useShownModeKind() !== null
  const focusBefore = useRef<Element | null>(null)
  const returnFocus = () => {
    if (focusBefore.current instanceof HTMLElement && focusBefore.current.isConnected) focusBefore.current.focus()
    focusBefore.current = null
  }

  useEventListener("window", "keydown", (event) => {
    if (!isAltOnly(event) || event.repeat || isKeyOwnedByTarget(event)) return
    const tool = sidebarToolKinds().find(({ sidebarTool }) => sidebarTool?.altKey === event.key.toLowerCase())
    if (!tool) return
    event.preventDefault()
    const active = document.activeElement
    toggleMode(tool, { repo: tool.sidebarTool?.scope === "project" ? repoInFront() : null })
    const isOpen = openViews.get().some((view) => view.kind === tool.kind)
    if (!isOpen) return returnFocus()
    focusBefore.current ??= active
    // The sidebar shows the mode with the next render
    requestAnimationFrame(() => document.querySelector<HTMLElement>(`[${NAVIGATOR_ATTRIBUTE}]`)?.focus())
  }, { active: isEnabled, capture: true })

  // Heard last: a menu, dialog, field or running turn that takes Escape comes first
  useEventListener("window", "keydown", (event) => {
    if (event.defaultPrevented || event.isComposing || isKeyOwnedByTarget(event)) return
    if (event.key === "Escape" && !isInWindow(event.target) && (uncoverCenter() || closeStage() || closePagesOverCompanion() || leaveMode() || leaveTabItem())) {
      event.preventDefault()
      return returnFocus()
    }
    const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : null
    const navigator = event.target instanceof Element ? event.target.closest(`[${NAVIGATOR_ATTRIBUTE}]`) : null
    if (!isModeOpen || step === null || !navigator || isEditableTarget(event.target, { includeSelect: true })) return
    event.preventDefault()
    focusEntry(navigator, step)
  })
  return null
}
