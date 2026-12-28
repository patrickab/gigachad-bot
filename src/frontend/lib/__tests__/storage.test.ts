import { afterEach, expect, it, vi } from "vitest"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"

afterEach(() => vi.unstubAllGlobals())

it("reads a value the browser refuses from memory until a later write stores one", () => {
  const stored = new Map<string, string>()
  let isFull = false
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => {
      if (isFull) throw new DOMException("full", "QuotaExceededError")
      stored.set(key, value)
    },
  })
  writeStorageOrMemory("draft", "stored")

  isFull = true
  writeStorageOrMemory("draft", "refused")

  expect(readStorageOrMemory("draft")).toBe("refused")
  expect(stored.get("draft")).toBe("stored")

  isFull = false
  writeStorageOrMemory("draft", "later")

  expect(readStorageOrMemory("draft")).toBe("later")
  expect(stored.get("draft")).toBe("later")
})
