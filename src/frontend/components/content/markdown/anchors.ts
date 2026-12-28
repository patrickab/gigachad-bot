// Markdown anchors: `[Title](#title)` jumps to the heading with that GitHub slug, or to an explicit `<a id="title">`.
// They resolve inside a root, as equal headings of a page's many texts would clash as DOM ids.

import type { MouseEvent } from "react"

const ID_PREFIX = "user-content-" // the sanitizer puts it before ids written in the markdown

/** The heading's text as shown: KaTeX holds each formula twice, its MathML copy is left out. */
export const headingTitle = (heading: Element) =>
  [...heading.childNodes].map((node) => (node instanceof Element && node.querySelector(".katex-html")?.textContent) || node.textContent).join("")

const TEXT_SELECTOR = "[data-markdown-root]"

/** The markdown texts `root` stands for: itself, or those directly inside it, not those deeper down such as reasoning. */
export const textsOf = (root: Element): Element[] =>
  root.matches(TEXT_SELECTOR) ? [root] : [...root.querySelectorAll(`:scope > ${TEXT_SELECTOR}`)]

const findInTexts = (root: Element, selector: string) => textsOf(root).flatMap((text) => [...text.querySelectorAll(selector)])

/** As GitHub makes it. */
const slugOf = (title: string) => title.trim().toLowerCase().replace(/[^\p{L}\p{M}\p{N}\p{Pc}\- ]/gu, "").replaceAll(" ", "-")

/** Scrolls to `element` and opens the toggles it is folded in. */
function jumpTo(element: Element) {
  for (let fold = element.closest("details"); fold; fold = fold.parentElement?.closest("details") ?? null) fold.open = true
  const isStill = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
  element.scrollIntoView({ block: "start", behavior: isStill ? "auto" : "smooth" })
}

/** Every heading of `root` with its slug. Repeated ones count up as on GitHub: `title`, `title-1`. */
export function headingSlugs(root: Element): Map<Element, string> {
  const seen = new Map<string, number>()
  return new Map(findInTexts(root, "h1, h2, h3, h4, h5, h6").map((heading) => {
    const slug = slugOf(headingTitle(heading)) || "section"
    const count = seen.get(slug) ?? 0
    seen.set(slug, count + 1)
    return [heading, count ? `${slug}-${count}` : slug]
  }))
}

/** What `href` (`#slug`) names inside `root`. */
function anchorTarget(root: Element, href: string): Element | null {
  if (!href.startsWith("#") || href.length < 2) return null
  let name = href.slice(1)
  try { name = decodeURIComponent(name) } catch { /* a stray % is part of the name */ }
  const explicit = findInTexts(root, "[id], [name]").find((element) =>
    [element.id, element.getAttribute("name")].some((id) => id === name || id === ID_PREFIX + name))
  if (explicit) return explicit
  return [...headingSlugs(root)].find(([, slug]) => slug === name.toLowerCase())?.[0] ?? null
}

/** Click handler of a root: jumps to what the clicked link names inside it, false when it names nothing there. */
export function followAnchorLink(event: MouseEvent<Element>): boolean {
  if (event.defaultPrevented) return false
  const href = (event.target as Element).closest("a")?.getAttribute("href")
  const anchor = href ? anchorTarget(event.currentTarget, href) : null
  if (!anchor) return false
  event.preventDefault()
  jumpTo(anchor)
  return true
}
