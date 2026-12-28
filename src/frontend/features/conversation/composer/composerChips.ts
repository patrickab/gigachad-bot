// Composer chips: labeled text staged above a conversation's draft and appended to its next message, e.g. a file selection or a large paste.
"use client"

import { useCallback } from "react"
import { createDraftStore, useDraftValue } from "./draftStore"

export interface ComposerChip {
  id: string
  label: string
  text: string
}

/** A paste longer than this many characters or lines becomes a chip instead of filling the draft. */
export const LARGE_PASTE_CHARS = 2000
export const LARGE_PASTE_LINES = 30

const NO_CHIPS: readonly ComposerChip[] = []

const chipStore = createDraftStore<readonly ComposerChip[]>({
  storagePrefix: "gigachad:chips:",
  empty: NO_CHIPS,
  isEmpty: (chips) => chips.length === 0,
  parse: parseChips,
  serialize: (chips) => JSON.stringify(chips),
})

function parseChips(stored: string): readonly ComposerChip[] {
  try {
    const parsed: unknown = JSON.parse(stored)
    return Array.isArray(parsed) ? parsed.filter(isChip) : NO_CHIPS
  } catch {
    return NO_CHIPS
  }
}

function isChip(value: unknown): value is ComposerChip {
  const chip = value as Partial<ComposerChip> | null
  return typeof chip?.id === "string" && typeof chip.label === "string" && typeof chip.text === "string"
}

/** Stage a chip after those already waiting in the composer of `draftKey`, which need not be open. */
export function stageChip(draftKey: string, { label, text }: { label: string; text: string }): void {
  chipStore.write(draftKey, [...chipStore.read(draftKey), { id: crypto.randomUUID(), label, text }])
}

export function stagedChips(draftKey: string): readonly ComposerChip[] {
  return chipStore.read(draftKey)
}

export function clearChips(draftKey: string): void {
  if (stagedChips(draftKey).length > 0) chipStore.write(draftKey, NO_CHIPS)
}

/** Move the chips of `from` behind those of `to`. */
export function moveChips(from: string, to: string): void {
  const moved = stagedChips(from)
  if (from === to || moved.length === 0) return
  chipStore.write(to, [...stagedChips(to), ...moved])
  chipStore.write(from, NO_CHIPS)
}

/** `draft` followed by each chip's text verbatim, blank-line separated, empty parts skipped. */
export function withChips(draft: string, chips: readonly ComposerChip[]): string {
  return [draft, ...chips.map((chip) => chip.text)].filter((part) => part.length > 0).join("\n\n")
}

/** The chip a paste of `text` becomes, null when it is small enough for the draft. A trailing newline is not a line. */
export function largePasteChip(text: string): { label: string; text: string } | null {
  const lines = text.replace(/\r?\n$/, "").split(/\r?\n/).length
  if (text.length <= LARGE_PASTE_CHARS && lines <= LARGE_PASTE_LINES) return null
  return { label: `pasted text · ${lines} ${lines === 1 ? "line" : "lines"}`, text }
}

/** The chips of the composer of `draftKey`, null keeps them in memory only. */
export function useComposerChips(draftKey: string | null) {
  const { key, value: chips } = useDraftValue(chipStore, draftKey)
  return {
    chips,
    stage: useCallback((chip: { label: string; text: string }) => stageChip(key, chip), [key]),
    update: useCallback((id: string, text: string) => chipStore.write(key, stagedChips(key).map((chip) => (chip.id === id ? { ...chip, text } : chip))), [key]),
    remove: useCallback((id: string) => chipStore.write(key, stagedChips(key).filter((chip) => chip.id !== id)), [key]),
    clear: useCallback(() => clearChips(key), [key]),
    /** Put `sent` back before the chips staged since. */
    restore: useCallback((sent: readonly ComposerChip[]) => chipStore.write(key, [...sent, ...stagedChips(key)]), [key]),
  }
}
