// Finds text in what the page shows, for the find bar (components/ui/FindBar).
// - A hit may span inline markup ("a **bold** word"), never two blocks
// - Only rendered text counts: hidden tabs, faded-out controls and text an editor has not drawn (far off screen) are no hits
// - While a modal is open only the modal is searched
// - A conversation's collapsed or unmounted turns are searched in the text their column names (`FoldingColumn`): such a hit has no
//   range until its turn is unfolded

/** More hits than anyone steps through; a one-letter query on a long page stays fast. */
export const MAX_HITS = 1000

/** Sent to a scroll container right before `revealHit` moves it for the reader: one that follows its end stops doing so. */
export const REVEAL_EVENT = "gc-reveal"

/**
 * Sent by `revealHit` to whatever clips a hit without scrolling, which may be a surface with a camera of its own.
 * Such a surface calls `preventDefault` and glides by `detail`, in screen px; zero, for a hit in view, ends a glide to a former hit.
 */
export const CAMERA_REVEAL_EVENT = "gc-camera-reveal"

declare global {
  interface HTMLElementEventMap { "gc-reveal": Event; "gc-camera-reveal": CustomEvent<{ x: number; y: number }> }
}

/** A turn whose text the page does not show, or shows the head of only. */
export interface FoldedTurn {
  key: string
  /** What the open turn shows, as markdown. */
  text: string
  /** Its collapsed card is on the page; the others all come before the first mounted turn. */
  isMounted: boolean
}

/** A column of turns, each in an element with its key as `data-turn-key`. */
export interface FoldingColumn {
  /** In the order of the column. */
  foldedTurns: () => FoldedTurn[]
  /** Opens the turn, on the page when this returns, and folds back the one opened before; null only folds back. */
  unfold: (key: string | null) => void
  /** The search ended: folds back the turn opened before without moving the view, so one in view stays open. */
  release: () => void
}

/** The `ordinal`-th hit in the text of a folded turn. */
export interface FoldedHit {
  column: FoldingColumn
  /** The turn's card, or the column while the turn is not mounted. */
  element: Element
  isMounted: boolean
  key: string
  ordinal: number
}

export type Hit = Range | FoldedHit

export const isFolded = (hit: Hit): hit is FoldedHit => "ordinal" in hit

/** The key of the turn `hit` is in, undefined outside of every column. */
export function turnKeyOf(hit: Hit): string | undefined {
  return isFolded(hit) ? hit.key : hit.startContainer.parentElement?.closest(`[${TURN_KEY}]`)?.getAttribute(TURN_KEY) ?? undefined
}

const TURN_KEY = "data-turn-key"
const columns = new Map<Element, FoldingColumn>()

/** Has the folded turns of `element` searched; returns the end of it. */
export function registerFoldingColumn(element: Element, column: FoldingColumn): () => void {
  columns.set(element, column)
  return () => { columns.delete(element) }
}

const SKIPPED = "script, style, noscript, textarea, select, .katex-mathml, .sr-only, [inert], [data-find-bar]"
const BLOCK = ":not(a, abbr, b, bdi, cite, code, del, em, i, ins, kbd, mark, q, s, small, span, strong, sub, sup, u, var)"
/** Between two blocks in the searched text: no query matches it, not even its spaces. */
const BLOCK_BREAK = "\uFFFC"

export function isShown(element: Element): boolean {
  return element.checkVisibility?.({ opacityProperty: true, visibilityProperty: true }) ?? true
}

/** About the text a markdown is shown as, its blocks apart. Formulas and tables stay as written. */
function shownText(markdown: string): string {
  return markdown
    .replaceAll(BLOCK_BREAK, " ")
    .replace(/!\[[^\]\n]*\]\([^)\n]*\)/g, "")
    .replace(/\[([^\]\n]*)\]\([^)\n]*\)/g, "$1")
    .replace(/^[ \t]*(?:```.*|(?:#{1,6}|[-*+>]|\d+\.)[ \t]+)/gm, BLOCK_BREAK)
    .replace(/\*\*|~~|`/g, "")
    .replace(/(?<![\w*])\*(\S[^*\n]*)\*(?![\w*])/g, "$1")
    .replace(/\n\s*\n/g, BLOCK_BREAK)
}

const shownTexts = new WeakMap<FoldingColumn, Map<string, { markdown: string; text: string }>>()

/** `shownText` of a turn, kept while its markdown stays the same: a page is searched again on every key and change. */
function turnText(column: FoldingColumn, { key, text: markdown }: FoldedTurn): string {
  const texts = shownTexts.get(column) ?? new Map<string, { markdown: string; text: string }>()
  shownTexts.set(column, texts)
  const known = texts.get(key)
  if (known?.markdown === markdown) return known.text
  const text = shownText(markdown)
  texts.set(key, { markdown, text })
  return text
}

/** The query as typed, case-insensitive, any run of whitespace matching any other. Null without anything to find. */
function queryPattern(query: string): RegExp | null {
  const words = query.trim().split(/\s+/).filter(Boolean)
  if (words.length === 0 || query.includes(BLOCK_BREAK)) return null
  return new RegExp(words.map((word) => word.replace(/[\\^$.*+?()[\]{}|/]/g, "\\$&")).join("\\s+"), "giu")
}

/** What a search covers: the innermost open modal, else the page. */
function searchRoot(): Element {
  return [...document.querySelectorAll("[aria-modal='true']")].findLast(isShown) ?? document.body
}

/** The shown places of `query` in document order: the `MAX_HITS` around the text on screen when there are more. */
export function findInPage(query: string, root: Element = searchRoot()): Hit[] {
  const pattern = queryPattern(query)
  if (!pattern) return []
  const nodes: { node: Node; start: number; folded?: Omit<FoldedHit, "ordinal"> }[] = []
  let text = ""
  let lastBlock: Element | null = null
  const addFolded = (column: FoldingColumn, turn: FoldedTurn, element: Element) => {
    text += BLOCK_BREAK
    nodes.push({ node: element, start: text.length, folded: { column, element, isMounted: turn.isMounted, key: turn.key } })
    text += turnText(column, turn) + BLOCK_BREAK
    lastBlock = null
  }
  const foldedCards = new Map<string, () => void>()
  const enterColumn = (element: Element, column: FoldingColumn) => {
    foldedCards.clear()
    for (const turn of column.foldedTurns()) {
      if (turn.isMounted) foldedCards.set(turn.key, () => addFolded(column, turn, element.querySelector(`[${TURN_KEY}="${CSS.escape(turn.key)}"]`) ?? element))
      else addFolded(column, turn, element)
    }
  }
  const visit = (parent: Element) => {
    const ownColumn = columns.get(parent)
    if (ownColumn && isShown(parent)) enterColumn(parent, ownColumn)
    for (const node of parent.childNodes) {
      if (node instanceof Text) {
        const block = parent.closest(BLOCK)
        if (block !== lastBlock) text += BLOCK_BREAK
        lastBlock = block
        nodes.push({ node, start: text.length })
        text += node.data
      } else if (node instanceof Element && !node.matches(SKIPPED)) {
        const addCard = foldedCards.get(node.getAttribute(TURN_KEY) ?? "")
        if (addCard) addCard()
        else if (node.localName === "br") text += "\n"
        else visit(node)
      }
    }
  }
  visit(root)

  const places: { first: number; last: number; start: number; end: number; ordinal?: number }[] = []
  let ordinal = 0
  let lastFolded = -1
  const shown = new Map<Element, boolean>()
  let at = 0
  for (const match of text.matchAll(pattern)) {
    const end = match.index + match[0].length
    while (at + 1 < nodes.length && nodes[at + 1].start <= match.index) at++
    let last = at
    while (last + 1 < nodes.length && nodes[last + 1].start < end) last++
    const { folded } = nodes[at]
    if (folded) {
      ordinal = at === lastFolded ? ordinal + 1 : 0
      lastFolded = at
      places.push({ first: at, last: at, start: match.index, end, ordinal })
      continue
    }
    const parent = nodes[at].node.parentElement
    if (!parent) continue
    if (!shown.has(parent)) shown.set(parent, isShown(parent))
    if (!shown.get(parent)) continue
    places.push({ first: at, last, start: match.index, end })
  }

  const hitOf = ({ first, last, start, end, ordinal = 0 }: (typeof places)[number]): Hit => {
    const { folded } = nodes[first]
    if (folded) return { ...folded, ordinal }
    const range = document.createRange()
    range.setStart(nodes[first].node, start - nodes[first].start)
    range.setEnd(nodes[last].node, end - nodes[last].start)
    return range
  }
  if (places.length <= MAX_HITS) return places.map(hitOf)

  const center = firstInView(places.length, (index) => nodes[places[index].first].node, (index) => hitOf(places[index]))
  const from = Math.max(0, Math.min(center - MAX_HITS / 2, places.length - MAX_HITS))
  return places.slice(from, from + MAX_HITS).map(hitOf)
}

/** Whether any part of a text node lies in the window. */
function isOnScreen(node: Node): boolean {
  const range = document.createRange()
  range.selectNodeContents(node)
  const { top, bottom, height } = range.getBoundingClientRect()
  return height > 0 && bottom > 0 && top < window.innerHeight
}

/** Where a new search starts: the first hit on screen, in the content, else in a collapsed card, else in a sidebar. */
export function firstHitInView(hits: readonly Hit[]): number {
  return firstInView(hits.length, (index) => { const hit = hits[index]; return isFolded(hit) ? hit.element : hit.startContainer }, (index) => hits[index])
}

/**
 * `firstHitInView` for hits whose ranges are made only when measured.
 * Measuring a range in a long text node (a log file) is slow, so its hits, which are in reading order, are bisected.
 */
function firstInView(count: number, nodeAt: (index: number) => Node, hitAt: (index: number) => Hit): number {
  const inContent = (node: Node) => !node.parentElement?.closest("aside")
  let inCard = -1
  let inSidebar = -1
  let offScreen = -1
  for (let start = 0, end = 0; start < count; start = end) {
    const node = nodeAt(start)
    while (end < count && nodeAt(end) === node) end++
    const isContent = inContent(node)
    if (isContent && offScreen < 0) offScreen = start
    if ((!isContent && inSidebar >= 0) || !isOnScreen(node)) continue
    const first = hitAt(start)
    if (isFolded(first)) {
      if (inCard < 0 && first.isMounted) inCard = start
      continue
    }
    let low = start
    let high = end
    while (low < high) {
      const middle = (low + high) >> 1
      const hit = hitAt(middle)
      if (isFolded(hit) || hit.getBoundingClientRect().top >= 0) high = middle
      else low = middle + 1
    }
    if (low === end) continue
    const hit = hitAt(low)
    if (isFolded(hit)) continue
    const { bottom, height } = hit.getBoundingClientRect()
    if (height === 0 || bottom > window.innerHeight) continue
    if (isContent) return low
    inSidebar = low
  }
  return Math.max(0, inCard >= 0 ? inCard : inSidebar >= 0 ? inSidebar : offScreen)
}

/** How far to move a content for its stretch from `start` to `end` to be centred between `from` and `to`; 0 while it lies between them. */
function centringShift(start: number, end: number, from: number, to: number): number {
  return start >= from && end <= to ? 0 : (from + to) / 2 - (start + end) / 2
}

/**
 * Center `hit` in every scroll container and camera surface around it that does not show it.
 * What lies above `clearTop` in the window is covered, by the find bar, and counts as not shown.
 * Scrolling is instant, so quick steps never race; a camera glides, and a next reveal takes over from where it is.
 */
export function revealHit(hit: Range, clearTop = 0): void {
  // Where the glides just started will have moved the hit
  const glide = { x: 0, y: 0 }
  for (let element = hit.startContainer.parentElement; element; element = element.parentElement) {
    const { overflowX, overflowY, paddingTop, paddingBottom } = getComputedStyle(element)
    const measured = hit.getBoundingClientRect()
    const rect = new DOMRect(measured.x + glide.x, measured.y + glide.y, measured.width, measured.height)
    const box = element.getBoundingClientRect()
    // Padding is room kept clear for what floats over the content, e.g. a chat's message box
    const bottom = box.bottom - (parseFloat(paddingBottom) || 0)
    const inner = box.top + (parseFloat(paddingTop) || 0)
    // A box that ends behind the bar has no clear part to show anything in
    const top = clearTop < bottom ? Math.max(inner, clearTop) : inner
    const scrolls = (overflow: string) => overflow === "auto" || overflow === "scroll"
    if (overflowX === "hidden" || overflowX === "clip") {
      const detail = { x: centringShift(rect.left, rect.right, box.left, box.right), y: centringShift(rect.top, rect.bottom, top, bottom) }
      const isTaken = !element.dispatchEvent(new CustomEvent(CAMERA_REVEAL_EVENT, { detail, cancelable: true }))
      if (isTaken) {
        glide.x += detail.x
        glide.y += detail.y
        continue
      }
    }
    if (scrolls(overflowY) && (rect.top < top || rect.bottom > bottom)) {
      element.dispatchEvent(new Event(REVEAL_EVENT))
      element.scrollBy({ top: rect.top + rect.height / 2 - (top + bottom) / 2, behavior: "instant" })
    }
    if (scrolls(overflowX) && (rect.left < box.left || rect.right > box.right)) {
      element.scrollBy({ left: rect.left + rect.width / 2 - (box.left + box.width / 2), behavior: "instant" })
    }
  }
}
