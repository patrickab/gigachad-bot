/**
 * DOM helpers every browser module of the viewer shares: element lookup and the one place HTML reaches the DOM.
 *
 * - `insertHtml` takes only HTML whose document strings went through `escapeHtml` or markdown through marked and
 *   DOMPurify (wiki.ts); the page's content security policy is the second layer
 */

/** The element `selector` names; the page template guarantees it exists. */
export function $(selector: string, root: ParentNode = document): HTMLElement {
  return root.querySelector(selector) as HTMLElement;
}

export function insertHtml(element: HTMLElement, html: string): void {
  // pi-lens-ignore: ast-grep:no-inner-html, ts-xss-dom-sink
  element.innerHTML = html;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
