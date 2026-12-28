/** DOM helpers shared by the page's modules. */

/** Only for elements that are sure to exist: a missing one is not reported. */
export function $(selector: string, root: ParentNode = document): HTMLElement {
  return root.querySelector(selector) as HTMLElement;
}

/** The one place HTML reaches the DOM: every string in `html` must be escaped, and markdown sanitised, before. */
export function insertHtml(element: HTMLElement, html: string): void {
  // pi-lens-ignore: ast-grep:no-inner-html, ts-xss-dom-sink
  element.innerHTML = html;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
