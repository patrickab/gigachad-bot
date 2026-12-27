// Finds text in what the page shows, for the find bar (components/ui/FindBar).
// - A hit may span inline markup ("a **bold** word"), never two blocks
// - Only rendered text counts: hidden tabs, faded-out controls and text an editor has not drawn (far off screen) are no hits
// - The page is searched by area (`findAreas`): each element with `data-find-area` (sidebars, floating windows), and the rest, the main
//   area. An open modal is the only area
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

/** Sent on the window once the user opened something in a tab: they go on there, wherever they opened it from. Not for a rename or a first save. */
export const MAIN_OPENED_EVENT = "gc-main-opened"

declare global {
  interface HTMLElementEventMap { "gc-reveal": Event; "gc-camera-reveal": CustomEvent<{ x: number; y: number }> }
  interface WindowEventMap { "gc-main-opened": Event }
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

export const MODAL = "[aria-modal='true']"
const AREA = "[data-find-area]"

/** The areas on the page, each searched on its own: the innermost open modal alone, else the main one, which is the body, and the marked ones. */
export function findAreas(): Element[] {
  const modal = [...document.querySelectorAll(MODAL)].findLast(isShown)
  if (modal) return [modal]
  return [document.body, ...[...document.querySelectorAll(AREA)].filter((area) => !area.closest("[inert]") && isShown(area))]
}

/** The area of `areas` a press on `target` or a focus there makes the active one. Undefined for what floats over the page, e.g. a menu. */
export function areaAt(target: Element, areas: readonly Element[]): Element | undefined {
  return target.closest(`main, ${AREA}`) ? areas.findLast((area) => area.contains(target)) : undefined
}

/** Where an area lies: the main one is the shown tab's. */
export function areaBox(area: Element): DOMRect {
  const box = area === document.body ? [...document.querySelectorAll("main")].find(isShown) ?? area : area
  return box.getBoundingClientRect()
}

export type Direction = "left" | "right" | "up" | "down"

/** The area nearest to `from` in a direction. Each other area lies in one: that of the longer way between the middles. */
export function neighbourArea(from: Element, direction: Direction, areas: readonly Element[]): Element | undefined {
  const middle = (area: Element) => { const { left, top, width, height } = areaBox(area); return { x: left + width / 2, y: top + height / 2 } }
  const start = middle(from)
  const isSideways = direction === "left" || direction === "right"
  const sign = direction === "left" || direction === "up" ? -1 : 1
  return areas.filter((area) => area !== from).map((area) => {
    const { x, y } = middle(area)
    const [along, across] = isSideways ? [sign * (x - start.x), y - start.y] : [sign * (y - start.y), x - start.x]
    return { area, along, across: Math.abs(across) }
  }).filter(({ along, across }) => along >= across).sort((first, second) => first.along - second.along)[0]?.area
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

/** The shown places of `query` in `area`, without the areas inside it, in document order: the `MAX_HITS` around the text on screen when there are more. */
export function findInPage(query: string, area: Element = findAreas()[0]): Hit[] {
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
  const isModal = area.matches(MODAL)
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
      } else if (node instanceof Element && !node.matches(SKIPPED) && (isModal || !node.matches(AREA))) {
        const addCard = foldedCards.get(node.getAttribute(TURN_KEY) ?? "")
        if (addCard) addCard()
        else if (node.localName === "br") text += "\n"
        else visit(node)
      }
    }
  }
  visit(area)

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

const scrolls = (overflow: string) => overflow === "auto" || overflow === "scroll"
const clips = (overflow: string) => scrolls(overflow) || overflow === "hidden" || overflow === "clip"

interface View { left: number; top: number; right: number; bottom: number }

/**
 * The part of the window that shows an element's content: what the boxes around it do not clip, below `clearTop`.
 * The returned function measures each box once, so it serves one look at the page.
 */
function viewsBelow(clearTop: number): (element: Element | null) => View {
  const page: View = { left: 0, top: clearTop, right: window.innerWidth, bottom: window.innerHeight }
  const views = new Map<Element, View>()
  const viewOf = (element: Element | null): View => {
    if (!element || element === document.body) return page
    const known = views.get(element)
    if (known) return known
    const { overflowX, overflowY, paddingTop, paddingBottom, position } = getComputedStyle(element)
    let view = position === "fixed" ? page : viewOf(element.parentElement)
    if (clips(overflowX) || clips(overflowY)) {
      const box = element.getBoundingClientRect()
      // As in `revealHit`: a scroller's padding is kept clear for what floats over its content
      const [above, below] = scrolls(overflowY) ? [parseFloat(paddingTop) || 0, parseFloat(paddingBottom) || 0] : [0, 0]
      view = { ...view }
      if (clips(overflowX)) Object.assign(view, { left: Math.max(view.left, box.left), right: Math.min(view.right, box.right) })
      if (clips(overflowY)) Object.assign(view, { top: Math.max(view.top, box.top + above), bottom: Math.min(view.bottom, box.bottom - below) })
    }
    views.set(element, view)
    return view
  }
  return viewOf
}

/** Whether any part of a node lies in `view`. */
function isPartlyIn(node: Node, view: View): boolean {
  const range = document.createRange()
  range.selectNodeContents(node)
  const { left, top, right, bottom, height } = range.getBoundingClientRect()
  return height > 0 && bottom > view.top && top < view.bottom && right > view.left && left < view.right
}

/** Whether the reader sees `hit`, by its middle: neither clipped by a box around it nor above `clearTop`, where the find bar covers it. */
export function isInView(hit: Hit, clearTop = 0): boolean {
  if (isFolded(hit)) return false
  const { left, top, right, bottom, height } = hit.getBoundingClientRect()
  const view = viewsBelow(clearTop)(hit.startContainer.parentElement)
  const [x, y] = [(left + right) / 2, (top + bottom) / 2]
  return height > 0 && y >= view.top && y <= view.bottom && x >= view.left && x <= view.right
}

/** Where a new search starts: the first hit in view, else the first in a collapsed card there, else the first. `clearTop` as in `isInView`. */
export function firstHitInView(hits: readonly Hit[], clearTop = 0): number {
  return firstInView(hits.length, (index) => { const hit = hits[index]; return isFolded(hit) ? hit.element : hit.startContainer }, (index) => hits[index], clearTop)
}

/**
 * `firstHitInView` for hits whose ranges are made only when measured.
 * Measuring a range in a long text node (a log file) is slow, so its hits, which are in reading order, are bisected.
 * One that only a long line's end hides counts: it is nearer than any other.
 */
function firstInView(count: number, nodeAt: (index: number) => Node, hitAt: (index: number) => Hit, clearTop = 0): number {
  const viewOf = viewsBelow(clearTop)
  const middleOf = ({ top, bottom }: DOMRect) => (top + bottom) / 2
  let inCard = -1
  for (let start = 0, end = 0; start < count; start = end) {
    const node = nodeAt(start)
    while (end < count && nodeAt(end) === node) end++
    const view = viewOf(node.parentElement)
    if (!isPartlyIn(node, view)) continue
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
      if (isFolded(hit) || middleOf(hit.getBoundingClientRect()) >= view.top) high = middle
      else low = middle + 1
    }
    if (low === end) continue
    const hit = hitAt(low)
    if (isFolded(hit)) continue
    const rect = hit.getBoundingClientRect()
    if (rect.height > 0 && middleOf(rect) <= view.bottom) return low
  }
  return Math.max(0, inCard)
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
