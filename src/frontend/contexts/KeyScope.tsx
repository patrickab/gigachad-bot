// Boxes beside the app, such as a canvas window over it, whose keys are their own, portalled menus and dialogs included.
// A window or document listener that changes something asks `useIsOwnKeyTarget`, so keys do not cross a box's edge.
"use client"

import { createContext, useContext, useEffect, useRef, type ComponentProps, type RefObject } from "react"

const KeyScopeContext = createContext<RefObject<HTMLElement | null> | null>(null)

/** The box around a component, null for the app itself. */
export const useKeyScope = () => useContext(KeyScopeContext)

/** The box pressed or focused last, null once something outside every box was. */
let lastUsed: HTMLElement | null = null

// Unlike `lastUsed` it ignores presses: moving a window leaves the focus where the user types
let lastFocused: HTMLElement | null = null

function visibleOrNull(box: HTMLElement | null): Element | null {
  if (!box?.isConnected) return null
  // Opacity counts: a collapsed side panel is only faded out
  return box.checkVisibility?.({ opacityProperty: true }) === false ? null : box
}

function boxNamed(name: string): HTMLElement | null {
  return document.querySelector<HTMLElement>(`[data-key-scope="${CSS.escape(name)}"]`)
}

/** The box a key or press on `target` belongs to, null for the app itself. */
export function keyScopeOf(target: EventTarget | null): Element | null {
  const isPage = !(target instanceof Element) || target === document.body || target === document.documentElement
  // A finished note or a removed button drops the focus to the page
  if (isPage) return visibleOrNull(lastUsed)
  const box = target.closest<HTMLElement>("[data-key-scope], [data-key-scope-handle]")
  return (box?.dataset.keyScopeHandle ? boxNamed(box.dataset.keyScopeHandle) : box) ?? visibleOrNull(lastFocused)
}

/** Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box. */
export function useIsOwnKeyTarget(): (target: EventTarget | null) => boolean {
  const scope = useKeyScope()
  return (target) => keyScopeOf(target) === (scope?.current ?? null)
}

/** A part of the box `name` that lies elsewhere on the page, such as the bar of a window. */
export function KeyScopeHandle({ name, ...props }: ComponentProps<"div"> & { name: string }) {
  return (
    <div
      {...props}
      data-key-scope-handle={name}
      onPointerDownCapture={() => { lastUsed = boxNamed(name) }}
      onFocusCapture={() => { lastUsed = lastFocused = boxNamed(name) }}
    />
  )
}

export function KeyScope({ name = "", hasOwnKeys = true, onPointerDownCapture, onFocusCapture, ...props }: ComponentProps<"div"> & { name?: string; hasOwnKeys?: boolean }) {
  const outer = useKeyScope()
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    // One per box: a function shared by all would be registered once, and the first box to close would take it from the others
    const pressOutside = () => { lastUsed = null }
    const focusOutside = () => { lastUsed = lastFocused = null }
    // The window hears a press before React does, whose events also reach the box from its portals
    window.addEventListener("pointerdown", pressOutside, true)
    window.addEventListener("focusin", focusOutside, true)
    return () => {
      window.removeEventListener("pointerdown", pressOutside, true)
      window.removeEventListener("focusin", focusOutside, true)
    }
  }, [])
  return (
    <KeyScopeContext value={hasOwnKeys ? ref : outer}>
      <div
        {...props}
        ref={ref}
        data-key-scope={hasOwnKeys ? name : undefined}
        onPointerDownCapture={(event) => { if (hasOwnKeys) lastUsed = ref.current; onPointerDownCapture?.(event) }}
        onFocusCapture={(event) => { if (hasOwnKeys) lastUsed = lastFocused = ref.current; onFocusCapture?.(event) }}
      />
    </KeyScopeContext>
  )
}
