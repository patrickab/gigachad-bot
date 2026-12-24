import { render } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { apiRoot, fileViewerRawUrl } from "@/lib/client"

const CONTENT = `<img src="images/sdf.png" alt="sdf"/> ![mesh](./mesh.png) ![remote](https://example.com/a.png)`

it("loads relative images from the document's folder through the file API, other images as they are", () => {
  const { container } = render(<LaTeXMarkdown content={CONTENT} imageDirectory="/home/me/nb" />)
  const sources = [...container.querySelectorAll("img")].map((image) => image.getAttribute("src"))

  expect(sources).toEqual([fileViewerRawUrl("/home/me/nb/images/sdf.png"), fileViewerRawUrl("/home/me/nb/./mesh.png"), "https://example.com/a.png"])
})

describe("addresses of a text without a folder", () => {
  const BLOCKED = "blocked"

  it.each([
    ["https://example.com/a", "https://example.com/a"],
    ["mailto:me@example.com", "mailto:me@example.com"],
    ["/chat?id=1", "/chat?id=1"],
    ["#setup", "#setup"],
    ["a.md", BLOCKED],
    ["./a.md", BLOCKED],
    ["../a.md", BLOCKED],
    ["?q", BLOCKED],
    ["//host/x", BLOCKED],
    ["/\\host", BLOCKED],
    ["\\\\host", BLOCKED],
    ["/&#9;/host", BLOCKED],
    ["javascript:alert(1)", BLOCKED],
    ["", BLOCKED],
  ])("link to %j: %s", (address, expected) => {
    const { container } = render(<LaTeXMarkdown content={`<a href="${address}">text</a>`} />)
    const link = container.querySelector("a")

    if (expected === BLOCKED) {
      expect(link).toBeNull()
      expect(container.querySelector("span.text-gray-500[title^='Blocked URL: ']")?.textContent).toBe("text [blocked]")
      return
    }
    expect(link?.getAttribute("href")).toBe(expected)
    expect(link?.target).toBe("_blank")
    expect(link?.rel).toBe("noopener noreferrer")
  })

  it.each([
    ["https://example.com/a.png", "https://example.com/a.png"],
    ["http://example.com/a.png", "http://example.com/a.png"],
    ["/mineru/a.png", `${apiRoot()}/mineru/a.png`],
    ["mailto:me@example.com", BLOCKED],
    ["data:image/png;base64,AAAA", BLOCKED],
    ["#setup", BLOCKED],
    ["a.png", BLOCKED],
    ["./a.png", BLOCKED],
    ["../a.png", BLOCKED],
    ["?q", BLOCKED],
    ["//host/x.png", BLOCKED],
    ["/\\host/x.png", BLOCKED],
    ["", BLOCKED],
  ])("image at %j: %s", (address, expected) => {
    const { container } = render(<LaTeXMarkdown content={`<img src="${address}" alt="mesh">`} />)

    expect(container.querySelector("img")?.getAttribute("src") ?? BLOCKED).toBe(expected)
    if (expected === BLOCKED) expect(container.querySelector("span.bg-gray-200")?.textContent).toBe("[Image blocked: mesh]")
  })

  it("drops a set of images that names another host", () => {
    const { container } = render(<LaTeXMarkdown content={`<picture><source srcset="/a.png 1x, //host/b.png 2x"><img src="/a.png"></picture>`} />)
    expect(container.querySelector("img")).not.toBeNull()
    expect(container.innerHTML).not.toContain("//host")
  })

  it("keeps a link and an image that are still being written", () => {
    const link = render(<LaTeXMarkdown streaming content="[text](https://exa" />).container
    expect(link.querySelector("a")?.textContent).toBe("text")
    const image = render(<LaTeXMarkdown streaming content="![mesh](https://exa" />).container
    expect(image.textContent).not.toContain("blocked")
  })
})
