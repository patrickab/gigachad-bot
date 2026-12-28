// Small shared UI helpers: class merge, key and target checks, error-to-text conversion, context size readouts.
// `describeError` shows any caught value; `errorMessage` substitutes a fallback for empty messages.
// lib/client/** must not import this file (lint boundary).

import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/** `950`, `12k`, `48.2k`: the token figure of a context readout. */
export function compactTokens(tokens: number): string {
  return tokens >= 1000 ? `${(tokens / 1000).toFixed(1).replace(/\.0$/, "")}k` : String(tokens)
}

/** Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past 200k, yellow past 400k. */
export function contextTone(tokens: number | null): string {
  if (tokens === null || tokens <= 200_000) return ""
  return tokens <= 400_000 ? "font-semibold" : "font-semibold text-warning"
}

/** True for key events typed into an element that takes every key while focused (`data-owns-keys`): Neovim, a shell, the agent's browser. */
export function isKeyOwnedByTarget(event: Event): boolean {
  return event.target instanceof Element && event.target.closest("[data-owns-keys]") !== null
}

/** Message of an `Error`, else the string form of `error`. */
export function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Message of `cause` when it is an `Error` with a non-empty message, else `fallback`. */
export function errorMessage(cause: unknown, fallback: string): string {
  return cause instanceof Error && cause.message ? cause.message : fallback
}

/** True when `target` takes typed text: an input, a textarea, a contenteditable element, and a select with `includeSelect`. */
export function isEditableTarget(target: EventTarget | null, { includeSelect = false }: { includeSelect?: boolean } = {}): boolean {
  if (!(target instanceof HTMLElement)) return false
  const tag = target.tagName
  return tag === "INPUT" || tag === "TEXTAREA" || (includeSelect && tag === "SELECT") || target.isContentEditable
}

/** True when Ctrl or Cmd is held, the platform-neutral shortcut modifier. */
export function isModKey(event: { ctrlKey: boolean; metaKey: boolean }): boolean {
  return event.ctrlKey || event.metaKey
}

/** True when Alt is the only modifier held, the modifier of the shell's shortcuts (Alt+T, Alt+A). */
export function isAltOnly(event: { altKey: boolean; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }): boolean {
  return event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey
}

/** Compact time from `thenMs` to `nowMs`: "now", "5m", "3h", "2d". */
export function compactElapsed(thenMs: number, nowMs: number): string {
  const minutes = Math.floor((nowMs - thenMs) / 60_000)
  if (minutes < 1) return "now"
  if (minutes < 60) return `${minutes}m`
  const hours = Math.floor(minutes / 60)
  return hours < 24 ? `${hours}h` : `${Math.floor(hours / 24)}d`
}

/** `950`, `11.5k`, `388k`, `1.05M`: three significant digits at most. */
export function formatCount(value: number): string {
  const scale = (n: number, unit: string) => `${Number(n.toPrecision(3))}${unit}`
  if (value < 1_000) return String(value)
  if (value < 999_500) return scale(value / 1_000, "k")
  return scale(value / 1_000_000, "M")
}

/** Copy of `set` with `value` removed when present, added otherwise. */
export function toggled<T>(set: ReadonlySet<T>, value: T): Set<T> {
  const next = new Set(set)
  if (!next.delete(value)) next.add(value)
  return next
}

/** True for a plain object (not null, not an array), its values typed `V`: the shape check before reading parsed JSON. */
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

/** Read `blob` as a `data:` URL. */
export function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as string)
    reader.onerror = () => reject(reader.error ?? new Error("Could not read blob"))
    reader.readAsDataURL(blob)
  })
}
