// Where the animated background plays: for a watching user only, never in a preview or an agent's browser.
import { render } from "@testing-library/react"
import { afterEach, beforeEach, expect, test, vi } from "vitest"

const startNightOcean = vi.hoisted(() => vi.fn(() => () => {}))
vi.mock("deepfocus-ambient", () => ({ startNightOcean, readSceneAnchor: () => null }))
vi.mock("@/contexts/SettingsContext", () => ({ useAnimatedBackground: () => true }))
vi.mock("@/hooks/useThemeName", () => ({ useThemeName: () => "dark" }))

import { AmbientBackdrop } from "../AmbientBackdrop"

beforeEach(() => {
  startNightOcean.mockClear()
  // jsdom has no canvas and prints an error for each request
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null)
})
afterEach(() => {
  vi.unstubAllEnvs()
  vi.restoreAllMocks()
  Reflect.deleteProperty(navigator, "webdriver")
})

test("the sea plays for a user who has it on", () => {
  render(<AmbientBackdrop />)
  expect(startNightOcean).toHaveBeenCalled()
})

test("a preview shows no sea", () => {
  vi.stubEnv("NEXT_PUBLIC_BASE_PATH", "/preview/8135")
  render(<AmbientBackdrop />)
  expect(startNightOcean).not.toHaveBeenCalled()
})

test("a browser driven by an agent shows no sea", () => {
  Object.defineProperty(navigator, "webdriver", { value: true, configurable: true })
  render(<AmbientBackdrop />)
  expect(startNightOcean).not.toHaveBeenCalled()
})
