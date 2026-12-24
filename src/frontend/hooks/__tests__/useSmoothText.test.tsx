import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { useSmoothText } from "../useSmoothText"

// The setup file reduces motion for every test
vi.mock("framer-motion", () => ({ useReducedMotion: () => false }))

beforeEach(() => { vi.useFakeTimers() })
afterEach(() => { vi.useRealTimers() })

const LONGER = `Hello${" world".repeat(50)}`

it("grows towards a longer text in steps and then shows it whole", () => {
  const { result, rerender } = renderHook(({ text }) => useSmoothText(text), { initialProps: { text: "Hello" } })
  expect(result.current).toBe("Hello")

  rerender({ text: LONGER })
  expect(result.current).toBe("Hello")
  act(() => { vi.advanceTimersByTime(80) })
  expect(result.current.length).toBeGreaterThan("Hello".length)
  expect(result.current.length).toBeLessThan(LONGER.length)
  expect(LONGER.startsWith(result.current)).toBe(true)
  act(() => { vi.advanceTimersByTime(3_000) })
  expect(result.current).toBe(LONGER)
})

it("shows a text that changed otherwise at once", () => {
  const { result, rerender } = renderHook(({ text }) => useSmoothText(text), { initialProps: { text: "Hello" } })

  rerender({ text: "Bye" })

  expect(result.current).toBe("Bye")
})
