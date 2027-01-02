// Accepting the phone offer makes the app's bare address open the phone UI, until the phone UI's link back clears it.
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { phoneStartScript } from "@/lib/settings/phoneStart"
import { DesktopUiLink, PhoneOffer } from "../PhoneOffer"
import { SESSIONS_HREF } from "../routes"

let isPhone = true
const matchMedia = () => ({ matches: isPhone, addEventListener: () => {}, removeEventListener: () => {} })

/** Where the head script sends a page opened at `address`, null where it stays. */
function forwardedTo(address: string): string | null {
  const replace = vi.fn()
  const { pathname, search, hash } = new URL(address, "http://localhost")
  const run = new Function("location", "matchMedia", phoneStartScript("", SESSIONS_HREF))
  run({ pathname, search, hash, replace }, matchMedia)
  return replace.mock.calls[0]?.[0] ?? null
}

// jsdom cannot follow links and complains when a click would
window.addEventListener("click", (event) => event.preventDefault())

function acceptOffer() {
  render(<PhoneOffer />)
  fireEvent.click(screen.getByRole("link", { name: "Open phone UI" }))
  cleanup()
}

beforeEach(() => {
  isPhone = true
  localStorage.clear()
  vi.stubGlobal("matchMedia", matchMedia)
})

describe("the choice of the phone UI", () => {
  it.each([
    ["/", true, SESSIONS_HREF],
    ["/?open=abc", true, null],
    ["/#handoff=1&text=hi", true, null],
    ["/share", true, null],
    ["/", false, null],
  ])("after accepting, %s (phone screen: %s) forwards to %s", (address, onPhoneScreen, target) => {
    acceptOffer()
    isPhone = onPhoneScreen
    expect(forwardedTo(address)).toBe(target)
  })

  it("keeps the desktop UI where the offer was only dismissed", () => {
    render(<PhoneOffer />)
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }))
    expect(forwardedTo("/")).toBeNull()
  })

  it("is cleared by the link back to the desktop UI", () => {
    acceptOffer()
    render(<DesktopUiLink />)
    fireEvent.click(screen.getByRole("link", { name: "Desktop UI" }))
    expect(forwardedTo("/")).toBeNull()
  })
})
