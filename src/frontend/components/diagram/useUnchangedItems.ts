// Keeps cards and connections of a read-only diagram the same objects while their content is: a diagram rebuilds its whole
// list on every change, and React Flow renders each item again that is a new object.
// - The parts of a changed item are kept too, so a card that only moved keeps its `data`: a feature's memoized card compares that
// - An editable diagram merges into its live nodes with `reconcile` (nestedNodes.ts) instead
import { useMemo, useState } from "react"

type Item = { id: string }

const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && Object.getPrototypeOf(value) === Object.prototype

/** Whether two values hold the same data; anything but plain objects, arrays, maps and sets counts only as itself. */
function hasSameContent(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((value, index) => hasSameContent(value, b[index]))
  if (a instanceof Map && b instanceof Map) return a.size === b.size && [...a].every(([key, value]) => b.has(key) && hasSameContent(value, b.get(key)))
  if (a instanceof Set && b instanceof Set) return a.size === b.size && [...a].every((value) => b.has(value))
  if (!isPlainObject(a) || !isPlainObject(b)) return false
  const keys = Object.keys(a)
  return keys.length === Object.keys(b).length && keys.every((key) => Object.hasOwn(b, key) && hasSameContent(a[key], b[key]))
}

/** The previous object if nothing changed, else the next one with those of its properties that did not. */
function withUnchangedParts<T extends object>(previous: T, next: T): T {
  if (hasSameContent(previous, next)) return previous
  const kept = { ...next }
  for (const key of Object.keys(next) as Array<keyof T>) {
    if (hasSameContent(previous[key], next[key])) kept[key] = previous[key]
  }
  return kept
}

function createItemKeeper<T extends Item>() {
  let items: T[] = []
  return (next: T[]): T[] => {
    const previousById = new Map(items.map((item) => [item.id, item]))
    const kept = next.map((item) => {
      const previous = previousById.get(item.id)
      return previous ? withUnchangedParts(previous, item) : item
    })
    const isUnchanged = kept.length === items.length && kept.every((item, index) => item === items[index])
    if (!isUnchanged) items = kept
    return items
  }
}

function createValueKeeper<T>() {
  let kept: { value: T } | null = null
  return (next: T): T => {
    if (kept === null || !hasSameContent(kept.value, next)) kept = { value: next }
    return kept.value
  }
}

/** The value given in the render before while its content is the same, else the new one. Memoize `value`: each new object is compared in full. */
export function useUnchangedValue<T>(value: T): T {
  const [keepUnchanged] = useState(() => createValueKeeper<T>())
  return useMemo(() => keepUnchanged(value), [keepUnchanged, value])
}

/** The given items, as the objects of the render before where their content is the same; the list itself too. */
export function useUnchangedItems<T extends Item>(items: T[]): T[] {
  const [keepUnchanged] = useState(() => createItemKeeper<T>())
  return useMemo(() => keepUnchanged(items), [keepUnchanged, items])
}
