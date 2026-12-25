// A box beside what the user works in (a canvas window over the app) whose keys are its own.
// - Keys pressed inside reach only what lies in the box, pressed outside never the box: a listener on the window or document that changes something asks `useIsOwnKeyTarget`
// - A key pressed while nothing has the focus belongs to the box used last, until something outside is pressed or focused: finishing a note or a button that goes away drops the focus to the page
// - A focused element outside keeps its keys while the box is only pressed: moving a window leaves the focus where the user types
// - Menus and dialogs portalled out of the box belong to it
// - A `KeyScopeHandle` elsewhere on the page, e.g. the bar of a window, counts as part of the box it names
"use client"

import { createContext, useContext, useEffect, useRef, type ComponentProps, type RefObject } from "react"

const KeyScopeContext = createContext<RefObject<HTMLElement | null> | null>(null)

/** The box around a component, null for the app itself. */
export const useKeyScope = () => useContext(KeyScopeContext)

/** The box pressed or focused last, null once something outside every box was. */
let lastUsed: HTMLElement | null = null

/** The box that holds the focus, also through a portal, or held it last; null once something outside every box got it. */
let lastFocused: HTMLElement | null = null

/** `box` while it is on screen: a closed one, one of a hidden tab or one in a collapsed side panel (faded out) has no keys. */
function onScreen(box: HTMLElement | null): Element | null {
  if (!box?.isConnected) return null
  return box.checkVisibility?.({ opacityProperty: true }) === false ? null : box
}

/** The box called `name`, null while it is not on the page. */
function boxNamed(name: string): HTMLElement | null {
  return document.querySelector<HTMLElement>(`[data-key-scope="${CSS.escape(name)}"]`)
}

/** The box a press on `target` belongs to, null for the app itself. */
export function keyScopeOf(target: EventTarget | null): Element | null {
  const isPage = !(target instanceof Element) || target === document.body || target === document.documentElement
  if (isPage) return onScreen(lastUsed)
  const box = target.closest<HTMLElement>("[data-key-scope], [data-key-scope-handle]")
  return (box?.dataset.keyScopeHandle ? boxNamed(box.dataset.keyScopeHandle) : box) ?? onScreen(lastFocused)
}

/** Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box. */
export function useIsOwnKeyTarget(): (target: EventTarget | null) => boolean {
  const scope = useKeyScope()
  return (target) => keyScopeOf(target) === (scope?.current ?? null)
}

/** Part of the box called `name` that lies outside it: pressed or focused, the box is the one used. */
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

/** The box itself; `name` lets a `KeyScopeHandle` refer to it. Without `isBox` its keys belong to what is around it, for content that is only sometimes in a box of its own. */
export function KeyScope({ name = "", isBox = true, onPointerDownCapture, onFocusCapture, ...props }: ComponentProps<"div"> & { name?: string; isBox?: boolean }) {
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
    <KeyScopeContext value={isBox ? ref : outer}>
      <div
        {...props}
        ref={ref}
        data-key-scope={isBox ? name : undefined}
        onPointerDownCapture={(event) => { if (isBox) lastUsed = ref.current; onPointerDownCapture?.(event) }}
        onFocusCapture={(event) => { if (isBox) lastUsed = lastFocused = ref.current; onFocusCapture?.(event) }}
      />
    </KeyScopeContext>
  )
}
