// Scrolling done for the reader where the pointer cannot reach the content, e.g. in a picker's preview.
// A view that moves its own scroll position can tell it from the browser's scrolling by layout.

const listeners = new WeakMap<Element, () => void>()

/** Call `listener` before each `scrollForReader` of `scroller`, in place of a former listener. Returns the release. */
export function listenForReaderScroll(scroller: Element, listener: () => void): () => void {
  listeners.set(scroller, listener)
  return () => {
    if (listeners.get(scroller) === listener) listeners.delete(scroller)
  }
}

/** Scroll `scroller` by a distance the reader asked for. */
export function scrollForReader(scroller: Element, distance: { top: number; left: number }): void {
  listeners.get(scroller)?.()
  scroller.scrollBy(distance)
}
