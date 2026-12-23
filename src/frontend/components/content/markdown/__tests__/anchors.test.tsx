import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"

const jumped: Element[] = []

beforeEach(() => {
  jumped.length = 0
  Element.prototype.scrollIntoView = vi.fn(function (this: Element) { jumped.push(this) })
})
afterEach(() => { Reflect.deleteProperty(Element.prototype, "scrollIntoView") })

async function clickLink(content: string) {
  render(<><LaTeXMarkdown content="# Setup" /><LaTeXMarkdown content={content} /></>)
  const link = await waitFor(() => screen.getByText("go"))
  return fireEvent.click(link)
}

it("jumps to the heading of its own text, not to an equal one elsewhere", async () => {
  expect(await clickLink("[go](#setup)\n\n## Setup")).toBe(false)
  expect(jumped.map((element) => element.tagName)).toEqual(["H2"])
})

it.each([
  ["punctuation and spaces", "[go](#whats-new-in-20)\n\n## What's new in 2.0?\n"],
  ["non-ASCII letters", "[go](#größe-über-alles)\n\n## Größe über alles\n"],
])("matches GitHub's slug: %s", async (_, content) => {
  await clickLink(content)
  expect(jumped).toHaveLength(1)
})

it("counts repeated headings", async () => {
  await clickLink("[go](#notes-1)\n\n## Notes\n\n### Notes\n")
  expect(jumped.map((element) => element.tagName)).toEqual(["H3"])
})

it("opens the toggle a heading is folded in", async () => {
  await clickLink("[go](#proof)\n\n<details><summary>More</summary>\n\n## Proof\n\n</details>\n")
  expect(jumped[0]?.closest("details")?.open).toBe(true)
})

it("leaves links that name nothing alone", async () => {
  await clickLink("[go](#nowhere)\n\n## Setup")
  expect(jumped).toHaveLength(0)
})

it("computes the outline as anchor links, repeated headings included", async () => {
  render(<LaTeXMarkdown outline content={"## One\n\n## Notes\n\n## Notes\n"} />)
  const nav = await screen.findByRole("navigation", { name: "Outline" })
  const links = [...nav.querySelectorAll("a")]
  expect(links.map((link) => link.getAttribute("href"))).toEqual(["#one", "#notes", "#notes-1"])
  fireEvent.click(links[2])
  expect(jumped).toEqual([screen.getAllByRole("heading", { name: "Notes" })[1]])
})
