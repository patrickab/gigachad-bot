// Which link and image addresses of a text without a folder of its own may leave it: the last step after Streamdown's sanitizer.
// - The sanitizer has already dropped dangerous schemes, so a scheme that is left is safe for a link
// - Document-relative addresses would resolve against the app's own page, `//host` leaves for another site: both show as blocked
// - An empty `<a id>` or `<a name>` is a jump target (anchors.ts), not a link. One with text may be a link the sanitizer took the address from: blocked
// - Only what is listed as safe passes: an address nobody thought of is blocked
// - Replaces Streamdown's rehype-harden, which copies the whole tree on every parse and lets document-relative addresses through

import type { HastNode } from "@/components/content/markdown/hast"

const SCHEME = /^[a-z][a-z\d+.-]*:/i
const IMAGE_SCHEME = /^https?:/i
/** One slash only: browsers read `//host` and `/\host` as another host. */
const ROOT_RELATIVE = /^\/(?![/\\])/
/** What browsers skip in an address: `/<tab>/host` is `//host` to them. */
const IGNORED_WHITESPACE = /^[ \t\n\r]+|[\t\n\r]+/g
/** Streamdown's address of an image that is still being written. */
const INCOMPLETE_IMAGE = "streamdown:incomplete-image"
const BLOCKED_LINK_CLASS = "text-gray-500"
const BLOCKED_IMAGE_CLASS = "inline-block bg-gray-200 dark:bg-gray-700 text-gray-600 dark:text-gray-400 px-3 py-1 rounded text-sm"

const asBrowserReads = (address: unknown) => typeof address === "string" ? address.replace(IGNORED_WHITESPACE, "") : ""

function isSafeLink(href: unknown): boolean {
  const address = asBrowserReads(href)
  return SCHEME.test(address) || ROOT_RELATIVE.test(address) || address.startsWith("#")
}

function isSafeImage(src: unknown): boolean {
  const address = asBrowserReads(src)
  return IMAGE_SCHEME.test(address) || ROOT_RELATIVE.test(address) || address === INCOMPLETE_IMAGE
}

/** Whether every image of a `srcset` (`address size, address size`) is safe. */
function isSafeImageSet(srcSet: unknown): boolean {
  return String(srcSet).split(",").every((image) => isSafeImage(image.trim().split(/\s/)[0]))
}

/** Whether `node`, an `a` element, only marks a place to jump to. */
function isJumpTarget({ properties = {}, children = [] }: HastNode): boolean {
  const isNamed = properties.id !== undefined || properties.name !== undefined
  return isNamed && properties.href === undefined && children.length === 0
}

function blocked(properties: HastNode["properties"], children: HastNode[]): HastNode {
  return { type: "element", tagName: "span", properties, children }
}

function checkedNode(node: HastNode): HastNode {
  const properties = node.properties ?? {}
  if (properties.srcSet !== undefined && !isSafeImageSet(properties.srcSet)) delete properties.srcSet
  if (node.tagName === "a") {
    if (isJumpTarget(node)) return node
    if (isSafeLink(properties.href)) {
      Object.assign(properties, { target: "_blank", rel: "noopener noreferrer" })
      return node
    }
    return blocked({ title: `Blocked URL: ${properties.href}`, className: BLOCKED_LINK_CLASS }, [...node.children ?? [], { type: "text", value: " [blocked]" }])
  }
  if (node.tagName === "img" && !isSafeImage(properties.src)) {
    return blocked({ className: BLOCKED_IMAGE_CLASS }, [{ type: "text", value: `[Image blocked: ${properties.alt || "No description"}]` }])
  }
  return node
}

function checkAddresses(parent: HastNode): void {
  parent.children?.forEach((child, index, siblings) => {
    checkAddresses(child)
    siblings[index] = checkedNode(child)
  })
}

/** Rehype plugin: opens safe links in a new tab and shows links and images with any other address as blocked. */
export function rehypeSafeAddresses() {
  return checkAddresses
}
