// Finds text in what the page shows, area by area, and scrolls to a hit. Hidden text is no hit, except in the collapsed
// turns of a conversation: such a hit has no range until its turn is unfolded.

export const MAX_HITS = 1000

/** Sent to a scroll container right before `revealHit` moves it: one that follows its end has to stop doing so. */
export const REVEAL_EVENT = "gc-reveal"

/**
 * Sent by `revealHit` to a box that clips a hit without scrolling. A surface with a camera calls `preventDefault` and
 * glides by `detail`, in screen px; zero ends a glide to a former hit.
 */
export const CAMERA_REVEAL_EVENT = "gc-camera-reveal"

/** Sent on the window once the user opened something in a tab. */
export const MAIN_OPENED_EVENT = "gc-main-opened"

declare global {
  interface HTMLElementEventMap { "gc-reveal": Event; "gc-camera-reveal": CustomEvent<{ x: number; y: number }> }
  interface WindowEventMap { "gc-main-opened": Event }
}

/** A turn of which the page shows nothing or only the head. */
export interface FoldedTurn {
  key: string
  /** What the open turn shows, as markdown. */
  text: string
  /** Its collapsed card is on the page. Turns that are not come before the first mounted one. */
  isMounted: boolean
}

/** A column of turns, each in an element with its key as `data-turn-key`. */
export interface FoldingColumn {
  foldedTurns: () => FoldedTurn[]
  /** Opens the turn, on the page when this returns, and folds back the one opened before; null opens none. */
  unfold: (key: string | null) => void
  /** Ends the search without moving the view: the opened turn folds back only when it is out of view. */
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

export function turnKeyOf(hit: Hit): string | undefined {
  return isFolded(hit) ? hit.key : hit.startContainer.parentElement?.closest(`[${TURN_KEY}]`)?.getAttribute(TURN_KEY) ?? undefined
}

const TURN_KEY = "data-turn-key"
const columns = new Map<Element, FoldingColumn>()

/** Has the folded turns of `element` searched until the returned function is called. */
export function registerFoldingColumn(element: Element, column: FoldingColumn): () => void {
  columns.set(element, column)
  return () => { columns.delete(element) }
}

export const MODAL = "[aria-modal='true']"
const AREA = "[data-find-area]"

/** The areas searched on their own: the innermost open modal alone, else the body as the main area, then the marked ones. */
export function findAreas(): Element[] {
  const modal = [...document.querySelectorAll(MODAL)].findLast(isShown)
  if (modal) return [modal]
  return [document.body, ...[...document.querySelectorAll(AREA)].filter((area) => !area.closest("[inert]") && isShown(area))]
}

/** The innermost area around `target`, undefined for what floats over the page, e.g. a menu. */
export function areaAt(target: Element, areas: readonly Element[]): Element | undefined {
  return target.closest(`main, ${AREA}`) ? areas.findLast((area) => area.contains(target)) : undefined
}

/** The box of an area, of the shown tab for the main one. */
export function areaBox(area: Element): DOMRect {
  const box = area === document.body ? [...document.querySelectorAll("main")].find(isShown) ?? area : area
  return box.getBoundingClientRect()
}

export type Direction = "left" | "right" | "up" | "down"

/** The nearest area in a direction, by the middles. Each area lies in one direction only, that of its longer way. */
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
/** Between two blocks in the searched text: no query matches across it. */
const BLOCK_BREAK = "\uFFFC"

export function isShown(element: Element): boolean {
  return element.checkVisibility?.({ opacityProperty: true, visibilityProperty: true }) ?? true
}

/** Roughly the text a markdown is shown as. Formulas and tables stay as written. */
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

function turnText(column: FoldingColumn, { key, text: markdown }: FoldedTurn): string {
  const texts = shownTexts.get(column) ?? new Map<string, { markdown: string; text: string }>()
  shownTexts.set(column, texts)
  const known = texts.get(key)
  if (known?.markdown === markdown) return known.text
  const text = shownText(markdown)
  texts.set(key, { markdown, text })
  return text
}

/** Ignores case and the kind and length of whitespace. Null without anything to find. */
function queryPattern(query: string): RegExp | null {
  const words = query.trim().split(/\s+/).filter(Boolean)
  if (words.length === 0 || query.includes(BLOCK_BREAK)) return null
  return new RegExp(words.map((word) => word.replace(/[\\^$.*+?()[\]{}|/]/g, "\\$&")).join("\\s+"), "giu")
}

/**
 * The places of `query` in `area`, without the areas inside it, in document order. A hit may span inline markup, never two
 * blocks. Of more than `MAX_HITS` those around the text on screen.
 */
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
 * The returned function tells which part of the window, below `clearTop`, shows an element's content.
 * It measures each box once: get a new one after the page moved.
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
      // A scroller's padding is kept clear for what floats over its content, as in `revealHit`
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

function isPartlyIn(node: Node, view: View): boolean {
  const range = document.createRange()
  range.selectNodeContents(node)
  const { left, top, right, bottom, height } = range.getBoundingClientRect()
  return height > 0 && bottom > view.top && top < view.bottom && right > view.left && left < view.right
}

/** Whether the reader sees the middle of `hit`. What lies above `clearTop` in the window is covered. */
export function isInView(hit: Hit, clearTop = 0): boolean {
  if (isFolded(hit)) return false
  const { left, top, right, bottom, height } = hit.getBoundingClientRect()
  const view = viewsBelow(clearTop)(hit.startContainer.parentElement)
  const [x, y] = [(left + right) / 2, (top + bottom) / 2]
  return height > 0 && y >= view.top && y <= view.bottom && x >= view.left && x <= view.right
}

/** The first hit in view, else the first in a collapsed card there, else 0. `clearTop` as in `isInView`. */
export function firstHitInView(hits: readonly Hit[], clearTop = 0): number {
  return firstInView(hits.length, (index) => { const hit = hits[index]; return isFolded(hit) ? hit.element : hit.startContainer }, (index) => hits[index], clearTop)
}

/** `firstHitInView` for hits whose ranges are made only when measured. One hidden only sideways, in a long line, counts. */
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
    // Bisected: measuring every range of a long text node, e.g. a log file, is slow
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

/** How far to move `start`-`end` to centre it in `from`-`to`; 0 when it already lies inside. */
function centringShift(start: number, end: number, from: number, to: number): number {
  return start >= from && end <= to ? 0 : (from + to) / 2 - (start + end) / 2
}

/** Centers `hit` in every scroll container and camera surface around it that does not show it. `clearTop` as in `isInView`. */
export function revealHit(hit: Range, clearTop = 0): void {
  // The way the hit still has to go in the glides just started
  const glide = { x: 0, y: 0 }
  for (let element = hit.startContainer.parentElement; element; element = element.parentElement) {
    const { overflowX, overflowY, paddingTop, paddingBottom } = getComputedStyle(element)
    const measured = hit.getBoundingClientRect()
    const rect = new DOMRect(measured.x + glide.x, measured.y + glide.y, measured.width, measured.height)
    const box = element.getBoundingClientRect()
    // Padding is room kept clear for what floats over the content, e.g. a message box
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
