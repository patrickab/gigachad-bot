// Who gets the Escape key when modals, forms and panels are open inside each other: the most recently activated layer.
// - Listens in the window's capture phase, so document and React handlers never see a key a layer took
// - An Escape pressed inside a `KeyScope` goes only to layers of that box, one pressed outside never to them, whichever layer was activated last
// - Layers of a hidden tab stay in the list and are skipped: registering them anew when the tab returns would put a
//   component's layer above the ones of the components inside it, whose effects run first
"use client"

import { useEffect, useLayoutEffect, useRef, type RefObject } from "react"
import { keyScopeOf, useKeyScope } from "@/contexts/KeyScope"
import { useTabActive } from "@/contexts/TabContext"
import { isTerminalKeyEvent } from "@/lib/utils"

interface EscapeLayer {
  isTabActive: boolean
  /** The box the layer lies in, null for the app itself. */
  scope: RefObject<HTMLElement | null> | null
  /** Whether the layer has a say in a key pressed here; one without a say is skipped. */
  covers: (target: Node) => boolean
  /** Null leaves the key to the elements it was pressed in. */
  onEscape: (() => void) | null
}

/** Active layers, innermost (most recently activated) last. */
const layers: RefObject<EscapeLayer>[] = []

// A terminal owns Escape while it has focus (`:q` or `exit` is the way out of a window holding it). An IME owns it mid-composition.
function handleEscape(event: KeyboardEvent) {
  if (event.key !== "Escape" || event.isComposing || isTerminalKeyEvent(event)) return
  const box = keyScopeOf(event.target)
  const top = layers.findLast(({ current }) => current.isTabActive && (current.scope?.current ?? null) === box && current.covers(event.target as Node))?.current
  if (!top?.onEscape) return
  event.preventDefault()
  event.stopImmediatePropagation()
  top.onEscape()
}

function useLayer(layer: Omit<EscapeLayer, "isTabActive" | "scope">, active: boolean) {
  const isTabActive = useTabActive()
  const scope = useKeyScope()
  const layerRef = useRef<EscapeLayer>({ ...layer, isTabActive, scope })
  useLayoutEffect(() => {
    layerRef.current = { ...layer, isTabActive, scope }
  })
  useEffect(() => {
    if (!active) return
    if (layers.length === 0) window.addEventListener("keydown", handleEscape, true)
    layers.push(layerRef)
    return () => {
      layers.splice(layers.indexOf(layerRef), 1)
      if (layers.length === 0) window.removeEventListener("keydown", handleEscape, true)
    }
  }, [active])
}

const coversEverything = () => true

/**
 * Give Escape to `onEscape` while `active` and its tab is the active one: the most recently activated layer wins, and nothing underneath sees the key.
 *
 * - A modal registers when it opens, an inline form inside it registers when editing starts, so the form closes first
 */
export function useEscapeLayer(onEscape: () => void, active = true) {
  useLayer({ covers: coversEverything, onEscape }, active)
}

/**
 * Keep an Escape pressed inside `boxRef` from the layers beneath while `active`, and leave it to the key handlers in the box.
 *
 * - For a box that closes something on Escape itself, after the menus open in it had their turn
 * - Pressed outside the box, Escape goes to the layers beneath as if this one were not there
 */
export function useEscapeWithin(boxRef: RefObject<HTMLElement | null>, active: boolean) {
  useLayer({ covers: (target) => boxRef.current?.contains(target) ?? false, onEscape: null }, active)
}
