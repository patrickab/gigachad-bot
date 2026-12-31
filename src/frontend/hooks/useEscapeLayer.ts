// Who gets the Escape key when modals, forms and panels are open inside each other: the most recently activated layer of the active tab.
// An Escape pressed inside a `KeyScope` goes only to layers of that box, one pressed outside never to them.
"use client"

import { useEffect, useLayoutEffect, useRef, type RefObject } from "react"
import { keyScopeOf, useKeyScope } from "@/contexts/KeyScope"
import { useReadTabActive } from "@/contexts/TabContext"
import { isKeyOwnedByTarget } from "@/lib/utils"

interface EscapeLayer {
  readIsTabActive: () => boolean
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
  if (event.key !== "Escape" || event.isComposing || isKeyOwnedByTarget(event)) return
  const box = keyScopeOf(event.target)
  const top = layers.findLast(({ current }) => current.readIsTabActive() && (current.scope?.current ?? null) === box && current.covers(event.target as Node))?.current
  if (!top?.onEscape) return
  event.preventDefault()
  event.stopImmediatePropagation()
  top.onEscape()
}

function useLayer(layer: Omit<EscapeLayer, "readIsTabActive" | "scope">, active: boolean) {
  const readIsTabActive = useReadTabActive()
  const scope = useKeyScope()
  const layerRef = useRef<EscapeLayer>({ ...layer, readIsTabActive, scope })
  useLayoutEffect(() => {
    layerRef.current = { ...layer, readIsTabActive, scope }
  })
  // Not registered anew when the tab returns: a component's layer would land above those of the components inside it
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

/** Give Escape to `onEscape` while `active` and its tab is the active one: the most recently activated layer wins, and nothing underneath sees the key. */
export function useEscapeLayer(onEscape: () => void, active = true) {
  useLayer({ covers: coversEverything, onEscape }, active)
}

const isInside = (box: RefObject<HTMLElement | null>, target: Node) => box.current?.contains(target) ?? false

/** Keep an Escape pressed inside `boxRef` from the layers beneath while `active`, and leave it to the key handlers in the box. */
export function useEscapeWithin(boxRef: RefObject<HTMLElement | null>, active: boolean) {
  useLayer({ covers: (target) => isInside(boxRef, target), onEscape: null }, active)
}

/** `useEscapeLayer` for a menu made of `boxes`: an Escape pressed inside one of them is left to the key handlers there. */
export function useMenuEscapeLayer(boxes: RefObject<HTMLElement | null>[], onEscape: () => void, active: boolean) {
  useEscapeLayer(onEscape, active)
  // Registered second, so it lies on top
  useLayer({ covers: (target) => boxes.some((box) => isInside(box, target)), onEscape: null }, active)
}
