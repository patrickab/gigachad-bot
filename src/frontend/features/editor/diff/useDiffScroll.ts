// Which file of a diff is selected: follows the scroll position, and jumps to a file or a review note.
import { useCallback, useEffect, useRef, useState, type RefObject } from "react"
import type { RootDiffFiles } from "@/lib/domain/files"
import { prefersReducedMotion } from "@/lib/utils"

// Room for the sticky header and three code lines above the note
const NOTE_JUMP_OFFSET = 96

const GLIDE_DURATION_MS = 520
// A farther file starts this close, so every jump takes as long and the files between are not drawn
const MAX_GLIDE_VIEWPORTS = 1.5
const USER_SCROLL_EVENTS = ["wheel", "touchstart", "pointerdown", "keydown"] as const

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

/** Scrolls smoothly to `section` until the user scrolls. Returns what stops it; `onEnd` runs however it ends. */
function glideToSection(container: HTMLElement, section: HTMLElement, onEnd: () => void): () => void {
  const maxDistance = container.clientHeight * MAX_GLIDE_VIEWPORTS
  const distance = distanceToSection(container, section)
  const startDistance = Math.max(-maxDistance, Math.min(maxDistance, distance))
  const startTime = performance.now()
  let frame = 0

  const stop = () => {
    cancelAnimationFrame(frame)
    for (const event of USER_SCROLL_EVENTS) container.removeEventListener(event, stop)
    onEnd()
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

/** `blocked` pauses scroll tracking. `jumpToFile` and `registerSection` keep their identity. */
export function useDiffScroll(container: RefObject<HTMLElement | null>, files: RootDiffFiles["files"], blocked: boolean) {
  const [selected, setSelected] = useState<string | null>(null)
  const sections = useRef(new Map<string, HTMLElement>())
  const scrollFrame = useRef(0)
  const stopGlide = useRef<(() => void) | null>(null)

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
    if (prefersReducedMotion()) scrollToSection(element, section)
    else stopGlide.current = glideToSection(element, section, () => { stopGlide.current = null })
  }, [container])
  // At most once per frame, scroll events fire far more often. Not while gliding: the files passed would light up in turn
  const trackScroll = () => {
    if (blocked || scrollFrame.current || stopGlide.current) return
    scrollFrame.current = requestAnimationFrame(() => {
      scrollFrame.current = 0
      const element = container.current
      if (!element) return
      const top = element.getBoundingClientRect().top
      let visible = files[0]?.path ?? null
      for (const file of files) {
        const section = sections.current.get(file.path)
        if (!section || section.getBoundingClientRect().top > top + 8) break
        visible = file.path
      }
      setSelected(visible)
    })
  }
  useEffect(() => () => {
    cancelAnimationFrame(scrollFrame.current)
    stopGlide.current?.()
  }, [])

  return { selected, registerSection, jumpToFile, trackScroll }
}
