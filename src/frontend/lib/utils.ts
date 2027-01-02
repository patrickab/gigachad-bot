// Small shared UI helpers: class names, key and target checks, moving the focus, reduced motion, error texts, compact readouts and base64 data.

import type { KeyboardEvent as ReactKeyboardEvent } from "react"
import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/** Classes of a context readout, by tokens whatever the window: bold past 200k, yellow past 400k. */
export function contextTone(tokens: number | null): string {
  if (tokens === null || tokens <= 200_000) return ""
  return tokens <= 400_000 ? "font-semibold" : "font-semibold text-warning"
}

/** True for key events typed into an element that takes every key while focused (`data-owns-keys`): Neovim, a shell, the agent's browser. */
export function isKeyOwnedByTarget(event: Event): boolean {
  return event.target instanceof Element && event.target.closest("[data-owns-keys]") !== null
}

/** Moves the focus `step` places on among the `selector` elements of the handling element, round the ends. */
export function moveFocus(event: ReactKeyboardEvent<HTMLElement>, selector: string, step: 1 | -1) {
  const targets = [...event.currentTarget.querySelectorAll<HTMLElement>(selector)]
  const at = targets.indexOf(document.activeElement as HTMLElement)
  if (at < 0) return
  event.preventDefault()
  targets[(at + step + targets.length) % targets.length].focus()
}

export function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** `fallback` unless `cause` is an `Error` with a non-empty message. */
export function errorMessage(cause: unknown, fallback: string): string {
  return cause instanceof Error && cause.message ? cause.message : fallback
}

export function isEditableTarget(target: EventTarget | null, { includeSelect = false }: { includeSelect?: boolean } = {}): boolean {
  if (!(target instanceof HTMLElement)) return false
  const tag = target.tagName
  return tag === "INPUT" || tag === "TEXTAREA" || (includeSelect && tag === "SELECT") || target.isContentEditable
}

/** Whether the system asks for reduced motion, read anew on each call. */
export function prefersReducedMotion(): boolean {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches
}

/** Whether Ctrl or Cmd is held. */
export function isModKey(event: { ctrlKey: boolean; metaKey: boolean }): boolean {
  return event.ctrlKey || event.metaKey
}

export function isAltOnly(event: { altKey: boolean; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }): boolean {
  return event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey
}

/** `now`, `5m`, `3h`, `2d`. */
export function compactElapsed(thenMs: number, nowMs: number): string {
  const minutes = Math.floor((nowMs - thenMs) / 60_000)
  if (minutes < 1) return "now"
  if (minutes < 60) return `${minutes}m`
  const hours = Math.floor(minutes / 60)
  return hours < 24 ? `${hours}h` : `${Math.floor(hours / 24)}d`
}

/** `950`, `11.5k`, `388k`, `1.05M`, `1.23B`: three significant digits at most. */
export function formatCount(value: number): string {
  const scale = (n: number, unit: string) => `${Number(n.toPrecision(3))}${unit}`
  if (value < 1_000) return String(value)
  if (value < 999_500) return scale(value / 1_000, "k")
  if (value < 999_500_000) return scale(value / 1_000_000, "M")
  return scale(value / 1_000_000_000, "B")
}

export function toggled<T>(set: ReadonlySet<T>, value: T): Set<T> {
  const next = new Set(set)
  if (!next.delete(value)) next.add(value)
  return next
}

/** Whether `value` is an object, not null or an array; the value type `V` is not checked. */
export function isRecord<V = unknown>(value: unknown): value is Record<string, V> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

type PropComparisons<Props> = { [Name in keyof Props]-?: (previous: Props[Name], next: Props[Name]) => boolean }

/** A `memo` comparison whose type demands one for every prop, so a new prop cannot be left out. */
export function comparePropsBy<Props extends object>(comparisons: PropComparisons<Props>): (previous: Props, next: Props) => boolean {
  const names = Object.keys(comparisons) as (keyof Props)[]
  const isSameProp = <Name extends keyof Props>(name: Name, previous: Props, next: Props) => comparisons[name](previous[name], next[name])
  return (previous, next) => names.every((name) => isSameProp(name, previous, next))
}

export function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as string)
    reader.onerror = () => reject(reader.error ?? new Error("Could not read blob"))
    reader.readAsDataURL(blob)
  })
}

/** Files of base64 images that carry no name, named `image-<position>.<subtype>`. */
export function filesOfBase64Images(images: readonly { data: string; mimeType: string }[]): File[] {
  return images.map(({ data, mimeType }, index) => {
    const bytes = Uint8Array.from(atob(data), (character) => character.charCodeAt(0))
    return new File([bytes], `image-${index + 1}.${mimeType.split("/")[1] ?? "png"}`, { type: mimeType })
  })
}
