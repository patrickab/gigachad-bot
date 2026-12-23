// Markdown anchors: `[Title](#title)` jumps to the heading with that GitHub slug, or to an explicit `<a id="title">`.
// Resolved inside the link's own markdown root: a page shows many texts, so equal headings would clash as DOM ids.

const ID_PREFIX = "user-content-" // the sanitizer puts it before ids written in the markdown

/** The heading's text as shown: KaTeX holds each formula twice, its MathML copy is left out. */
export const headingTitle = (heading: Element) =>
  [...heading.childNodes].map((node) => (node instanceof Element && node.querySelector(".katex-html")?.textContent) || node.textContent).join("")

/** GitHub's slug of a title. */
const slugOf = (title: string) => title.trim().toLowerCase().replace(/[^\p{L}\p{M}\p{N}\p{Pc}\- ]/gu, "").replaceAll(" ", "-")

/** Smooth unless the user prefers reduced motion. Opens the toggles the element is folded in. */
export function jumpTo(element: Element) {
  for (let fold = element.closest("details"); fold; fold = fold.parentElement?.closest("details") ?? null) fold.open = true
  const isStill = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
  element.scrollIntoView({ block: "start", behavior: isStill ? "auto" : "smooth" })
}

/** Every heading of `root` with its slug. Repeated ones count up as on GitHub: `title`, `title-1`. */
export function headingSlugs(root: Element): Map<Element, string> {
  const seen = new Map<string, number>()
  return new Map([...root.querySelectorAll("h1, h2, h3, h4, h5, h6")].map((heading) => {
    const slug = slugOf(headingTitle(heading)) || "section"
    const count = seen.get(slug) ?? 0
    seen.set(slug, count + 1)
    return [heading, count ? `${slug}-${count}` : slug]
  }))
}

/** What `href` (`#slug`) names inside `root`. */
export function anchorTarget(root: Element, href: string): Element | null {
  if (!href.startsWith("#") || href.length < 2) return null
  let name = href.slice(1)
  try { name = decodeURIComponent(name) } catch { /* a stray % is part of the name */ }
  const explicit = [...root.querySelectorAll("[id], [name]")].find((element) =>
    [element.id, element.getAttribute("name")].some((id) => id === name || id === ID_PREFIX + name))
  if (explicit) return explicit
  return [...headingSlugs(root)].find(([, slug]) => slug === name.toLowerCase())?.[0] ?? null
}
