// What the user has in front: surface, size class, device and whether an answer streams (contract browser-records).
// - Views report it from effects through `showSurface` and `setStreaming`; every record and request mark reads it
import { appPath } from "@/lib/paths"
import { platform } from "@/lib/platform"
import { isRecording } from "./recording"

export type Surface = "start" | "session" | "chat" | "canvas" | "document" | "workbench" | "board" | "task" | "plans" | "diff"
  | "plugin" | "sessions" | "files" | "other"
export type Device = "phone" | "app" | "desktop"
export type SizeClass = "0" | "1-9" | "10-99" | "100-999" | "1000+"

interface ShownSurface { surface: Surface; count?: number }

/** Panels beside a session: they are what the user looks at, also when the session was shown later. */
const PANELS: ReadonlySet<Surface> = new Set(["plans", "diff"])

const shownSurfaces: ShownSurface[] = []
let isAnswerStreaming = false

/** Note `surface` as shown, with the `count` of what it lists; call from an effect of the view, returns the release. */
export function showSurface(surface: Surface, count?: number): () => void {
  if (!isRecording()) return () => {}
  const shown = { surface, count }
  shownSurfaces.push(shown)
  return () => {
    const index = shownSurfaces.indexOf(shown)
    if (index !== -1) shownSurfaces.splice(index, 1)
  }
}

/** Note whether an answer streams in the view in front. */
export function setStreaming(isStreaming: boolean): void {
  if (isRecording()) isAnswerStreaming = isStreaming
}

export function isStreaming(): boolean {
  return isAnswerStreaming
}

export function sizeClassOf(count: number): SizeClass {
  if (count < 1) return "0"
  if (count < 10) return "1-9"
  if (count < 100) return "10-99"
  return count < 1_000 ? "100-999" : "1000+"
}

function currentDevice(): Device {
  const { pathname } = window.location
  const phoneRoot = appPath("/m")
  if (pathname === phoneRoot || pathname.startsWith(`${phoneRoot}/`)) return "phone"
  return platform.kind === "desktop" ? "app" : "desktop"
}

/** The surface in front, its size class where it is known, and the device. */
export function viewDetail(): { surface: Surface; device: Device; size?: SizeClass } {
  const front = shownSurfaces.findLast(({ surface }) => PANELS.has(surface)) ?? shownSurfaces.at(-1)
  return {
    surface: front?.surface ?? "other",
    device: currentDevice(),
    ...(front?.count !== undefined && { size: sizeClassOf(front.count) }),
  }
}
