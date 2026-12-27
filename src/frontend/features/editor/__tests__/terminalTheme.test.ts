import { afterEach, describe, expect, it, vi } from "vitest"

vi.mock("@gigachad/chat-ui/themeColors", () => ({
  toRgba: (color: string) => {
    const channels = color.match(/[\d.]+/g)?.map(Number)
    return channels && channels[3] !== 0 ? [channels[0], channels[1], channels[2], 1] : null
  },
}))

import { terminalTheme } from "../terminalTheme"

function on(background: string) {
  const element = document.createElement("div")
  element.style.backgroundColor = background
  document.body.appendChild(element)
  return terminalTheme(element)
}

afterEach(() => { document.body.replaceChildren() })

describe("terminalTheme", () => {
  it("leaves program colors alone on the app's own surfaces", () => {
    expect(on("rgb(26, 25, 21)").minimumContrast).toBe(1)
    expect(on("rgb(245, 242, 234)").minimumContrast).toBe(1)
  })

  it("holds program colors readable on a custom theme's middle surfaces", () => {
    expect(on("rgb(66, 65, 69)")).toMatchObject({ isLight: false, minimumContrast: 3 })
    expect(on("rgb(200, 200, 204)")).toMatchObject({ isLight: true, minimumContrast: 3 })
  })
})
