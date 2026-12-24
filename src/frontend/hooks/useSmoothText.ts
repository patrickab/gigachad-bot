"use client"

import { useEffect, useRef, useState } from "react"
import { useReducedMotion } from "framer-motion"

/** The text catches up with what arrived in about this time: the engine's interval between two updates of a message. */
const CATCH_UP_MS = 250
/** Each step renders the text anew: often enough to look steady, rarely enough to stay cheap. */
const STEP_MS = 40
/** A longer text shows at once: rendering it anew per step costs more than the steadiness is worth. */
const MAX_SMOOTH_CHARS = 20_000

/**
 * `text` growing steadily while it streams in, instead of jumping with every update; whole as soon as it has caught up.
 *
 * A text first seen shows whole, so does one that changed other than by growing, and every one under reduced motion.
 */
export function useSmoothText(text: string): string {
  const reduceMotion = useReducedMotion() === true
  const [shown, setShown] = useState(text)
  const target = useRef(text)
  useEffect(() => { target.current = text }, [text])
  const isBehind = shown !== text && text.startsWith(shown) && text.length <= MAX_SMOOTH_CHARS && !reduceMotion
  // What does not grow smoothly is shown whole and taken as shown, so later growth starts from it
  if (!isBehind && shown !== text) setShown(text)
  useEffect(() => {
    if (!isBehind) return
    const timer = setInterval(() => setShown((current) => grown(current, target.current)), STEP_MS)
    return () => clearInterval(timer)
  }, [isBehind])
  return isBehind ? shown : text
}

function grown(shown: string, text: string): string {
  if (!text.startsWith(shown)) return text
  const step = Math.max(2, Math.ceil(((text.length - shown.length) * STEP_MS) / CATCH_UP_MS))
  let end = Math.min(text.length, shown.length + step)
  const isInsidePair = /[\uDC00-\uDFFF]/.test(text[end] ?? "")
  if (isInsidePair) end += 1
  return text.slice(0, end)
}
