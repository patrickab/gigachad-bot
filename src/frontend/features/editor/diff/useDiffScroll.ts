// Which file of a diff is selected: the one at the middle of the pane, or the one jumped to until the user scrolls,
// also by stepping to a search hit. Also jumps to a file or a review note.
import { useCallback, useEffect, useRef, useState, type RefObject } from "react"
import type { RootDiffFiles } from "@/lib/domain/files"
import { REVEAL_EVENT } from "@/lib/findInPage"
import { prefersReducedMotion } from "@/lib/utils"

// Room for the sticky header and three code lines above the note
const NOTE_JUMP_OFFSET = 96

const GLIDE_DURATION_MS = 520
// A farther file starts this close, so every jump takes as long and the files between are not drawn
const MAX_GLIDE_VIEWPORTS = 1.5
// The find bar lies outside the pane: its scroll to a hit is announced by `REVEAL_EVENT`
const USER_SCROLL_EVENTS = ["wheel", "touchstart", "pointerdown", "keydown", REVEAL_EVENT] as const
// The left and right arrows scroll to a review note
const SCROLL_KEYS = new Set(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "PageUp", "PageDown", "Home", "End", " "])
const MIDDLE_BUTTON = 1
// Browsers round the scrolled distance
const SCROLL_END_TOLERANCE = 1

export function jumpToNote(container: HTMLElement, direction: 1 | -1) {
  const anchor = container.getBoundingClientRect().top + NOTE_JUMP_OFFSET
  const offsets = [...container.querySelectorAll("[data-review-note]")].map((note) => note.getBoundingClientRect().top - anchor)
  const target = direction > 0 ? offsets.find((offset) => offset > 1) : offsets.reverse().find((offset) => offset < -1)
  if (target !== undefined) container.scrollTop += target
}

const easeOut = (progress: number) => 1 - (1 - progress) ** 4

function distanceToSection(container: HTMLElement, section: HTMLElement) {
  return section.getBoundingClientRect().top - container.getBoundingClientRect().top
}

function scrollToSection(container: HTMLElement, section: HTMLElement) {
  container.scrollTop += distanceToSection(container, section)
}

/** Scrolls smoothly to `section` until the user scrolls. Returns what stops it. */
function glideToSection(container: HTMLElement, section: HTMLElement): () => void {
  const maxDistance = container.clientHeight * MAX_GLIDE_VIEWPORTS
  const distance = distanceToSection(container, section)
  const startDistance = Math.max(-maxDistance, Math.min(maxDistance, distance))
  const startTime = performance.now()
  let frame = 0

  const stop = () => {
    cancelAnimationFrame(frame)
    for (const event of USER_SCROLL_EVENTS) container.removeEventListener(event, stop)
  }
  // Measured anew each frame: patches that load meanwhile move the section
  const step = (now: number) => {
    const progress = Math.min(1, Math.max(0, (now - startTime) / GLIDE_DURATION_MS))
    const remainingDistance = startDistance * (1 - easeOut(progress))
    container.scrollTop += distanceToSection(container, section) - remainingDistance
    if (progress < 1) frame = requestAnimationFrame(step)
    else stop()
  }
  for (const event of USER_SCROLL_EVENTS) container.addEventListener(event, stop, { passive: true })
  frame = requestAnimationFrame(step)
  return stop
}

/**
 * Calls `onUserScroll` once, when the user scrolls `container`. Returns what stops waiting for it.
 *
 * A scroll event does not tell who scrolled. After a press or key it is the user's when the position differs from where
 * that input found it. A wheel event comes when the browser has already scrolled, so it counts by itself.
 */
function waitForUserScroll(container: HTMLElement, onUserScroll: () => void): () => void {
  const listeners = new AbortController()
  const options = { passive: true, signal: listeners.signal }
  let topAtInput: number | null = null

  const end = () => {
    listeners.abort()
    onUserScroll()
  }
  // Keeps the first position: a later input can come between a scroll and its event
  const noteInput = () => { topAtInput ??= container.scrollTop }
  container.addEventListener(REVEAL_EVENT, end, options)
  container.addEventListener("wheel", (event) => {
    if (event.deltaY !== 0) end()
  }, options)
  container.addEventListener("pointerdown", noteInput, options)
  container.addEventListener("keydown", (event) => {
    const isTyping = event.target instanceof HTMLTextAreaElement
    if (SCROLL_KEYS.has(event.key) && !isTyping) noteInput()
  }, options)
  // Only a click so far. A touch that scrolls ends in `pointercancel`, and the middle button scrolls after its release
  window.addEventListener("pointerup", (event) => {
    if (event.button !== MIDDLE_BUTTON) topAtInput = null
  }, options)
  container.addEventListener("scroll", () => {
    if (topAtInput !== null && container.scrollTop !== topAtInput) end()
  }, options)
  return () => listeners.abort()
}

/** The height in the window at which a file is current; beyond all files at the start and the end of the diff. */
function currentFileLine(container: HTMLElement): number {
  const { scrollTop, clientHeight, scrollHeight } = container
  if (scrollTop <= 0) return -Infinity
  if (scrollTop + clientHeight >= scrollHeight - SCROLL_END_TOLERANCE) return Infinity
  return container.getBoundingClientRect().top + clientHeight / 2
}

/** `blocked` pauses scroll tracking. `jumpToFile` and `registerSection` keep their identity. */
export function useDiffScroll(container: RefObject<HTMLElement | null>, files: RootDiffFiles["files"], blocked: boolean) {
  const [selected, setSelected] = useState<string | null>(null)
  const sections = useRef(new Map<string, HTMLElement>())
  const scrollFrame = useRef(0)
  const stopGlide = useRef<(() => void) | null>(null)
  /** Set while the file jumped to stays selected. */
  const stopWaitingForUser = useRef<(() => void) | null>(null)

  const registerSection = useCallback((path: string, element: HTMLElement | null) => {
    if (element) sections.current.set(path, element)
    else sections.current.delete(path)
  }, [])
  const jumpToFile = useCallback((path: string) => {
    setSelected(path)
    const element = container.current
    const section = sections.current.get(path)
    if (!element || !section) return
    stopGlide.current?.()
    stopWaitingForUser.current?.()
    stopWaitingForUser.current = waitForUserScroll(element, () => { stopWaitingForUser.current = null })
    if (prefersReducedMotion()) scrollToSection(element, section)
    else stopGlide.current = glideToSection(element, section)
  }, [container])
  // At most once per frame, scroll events fire far more often
  const trackScroll = () => {
    if (blocked || scrollFrame.current) return
    scrollFrame.current = requestAnimationFrame(() => {
      scrollFrame.current = 0
      const element = container.current
      // Asked only now: the same scroll event may have ended the wait, or a jump begun since
      if (!element || stopWaitingForUser.current) return
      const line = currentFileLine(element)
      let current = files[0]?.path ?? null
      for (const file of files) {
        const section = sections.current.get(file.path)
        if (!section || section.getBoundingClientRect().top > line) break
        current = file.path
      }
      setSelected(current)
    })
  }
  useEffect(() => () => {
    cancelAnimationFrame(scrollFrame.current)
    stopGlide.current?.()
    stopWaitingForUser.current?.()
  }, [])

  return { selected, registerSection, jumpToFile, trackScroll }
}
