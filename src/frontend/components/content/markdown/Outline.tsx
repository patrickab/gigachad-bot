// Outline of the headings in a long markdown text, without a title that opens it: one tick each beside the text, the
// titles on hover or focus. Its links jump only where `root` handles clicks with `followAnchorLink`.
"use client"

import { useEffect, useState, type RefObject } from "react"
import { headingSlugs, headingTitle, textsOf } from "@/components/content/markdown/anchors"

const HEADING_SELECTOR = ":is(h1, h2, h3, h4)"
const MIN_HEADINGS = 3

interface Heading { title: string; slug: string; level: number }

const headingElements = (root: HTMLElement) => textsOf(root)
  .flatMap((text) => [...text.querySelectorAll<HTMLElement>(`:scope > div > ${HEADING_SELECTOR}`)])
  .filter((element, index, all) => !(index === 0 && element.matches(":first-child") && all.every((other) => other === element || other.tagName > element.tagName)))

function readHeadings(root: HTMLElement): Heading[] {
  const elements = headingElements(root)
  const slugs = headingSlugs(root)
  const top = Math.min(...elements.map((element) => Number(element.tagName[1])))
  return elements.map((element) => ({
    title: headingTitle(element),
    slug: slugs.get(element) ?? "",
    level: Number(element.tagName[1]) - top,
  }))
}

export function Outline({ root }: { root: RefObject<HTMLDivElement | null> }) {
  const [headings, setHeadings] = useState<Heading[]>([])
  useEffect(() => {
    const host = root.current
    if (!host) return
    const read = () => setHeadings((shown) => {
      const next = readHeadings(host)
      return JSON.stringify(next) === JSON.stringify(shown) ? shown : next
    })
    const first = requestAnimationFrame(read)
    const observer = new MutationObserver(read)
    observer.observe(host, { childList: true, subtree: true, characterData: true })
    return () => { cancelAnimationFrame(first); observer.disconnect() }
  }, [root])

  if (headings.length < MIN_HEADINGS) return null
  return (
    <nav aria-label="Outline" className="gc-markdown gc-markdown-outline">
      <ul>
        {headings.map(({ title, slug, level }) => (
          <li key={slug} data-level={level}>
            <a href={`#${slug}`} aria-label={title}><span>{title}</span></a>
          </li>
        ))}
      </ul>
    </nav>
  )
}
