/**
 * Renders a nested-bullet tree of nodes with one-line descriptors (contract tree-render); pure, no I/O.
 *
 * - Line: `<indent>- <label>` or `<indent>- <label> — <descriptor>`; two spaces per level, level = segments - 1
 * - Keeps the order of `nodes`: never sorts and never invents a node, so a missing ancestor gets no line
 * - Narrowing with `under` or `depth` only hides lines, it never changes an indent
 * - Must stay byte for byte with repo-map's module map and repository index, which render through it
 * - Fails with `MemoryStoreError` of ts/util.ts: `invalid` for bad input, `not_found` for an unknown `under`
 */
import { MemoryStoreError } from "../util.ts";

export interface TreeNode {
  /** Identity of the node: '/'-separated non-empty segments, e.g. "work/projects". Unique within one call. */
  path: string;
  /** Text shown for the node; default: the last segment of `path`, also for "". Callers add their own suffix such as "/" or a root title. */
  label?: string;
  /** One line after the label; absent or "" renders the label alone. Callers compose markers, counts etc. into it. */
  descriptor?: string;
}

export interface TreeRenderOptions {
  /** Narrow to this node: its ancestors that are in `nodes`, the node itself and its descendants. Default: every node. */
  under?: string;
  /** Levels shown below `under`: 1 = its direct children only. Without `under`, levels shown from the top: 1 = the one-segment nodes only. Default: unlimited. */
  depth?: number;
}

const INDENT_UNIT = "  ";
const SEPARATOR = " — ";
const LINE_BREAK = /[\r\n]/;

function segmentsOf(path: string): string[] {
  return path.split("/");
}

function levelOf(path: string): number {
  return segmentsOf(path).length - 1;
}

function isAncestor(ancestorPath: string, path: string): boolean {
  return path.startsWith(`${ancestorPath}/`);
}

function assertSingleLine(text: string | undefined, what: string, path: string): void {
  if (text !== undefined && LINE_BREAK.test(text)) {
    throw new MemoryStoreError("invalid", `The ${what} of tree node "${path}" holds a line break; expected one line`);
  }
}

function assertValidNodes(nodes: readonly TreeNode[]): void {
  const seenPaths = new Set<string>();
  for (const node of nodes) {
    if (node.path === "") throw new MemoryStoreError("invalid", "A tree node has an empty path");
    if (segmentsOf(node.path).includes("")) {
      throw new MemoryStoreError("invalid", `Tree node path "${node.path}" has an empty segment`);
    }
    if (seenPaths.has(node.path)) throw new MemoryStoreError("invalid", `Tree node path "${node.path}" appears twice`);
    seenPaths.add(node.path);
    assertSingleLine(node.label, "label", node.path);
    assertSingleLine(node.descriptor, "descriptor", node.path);
  }
}

function assertValidOptions(nodes: readonly TreeNode[], { under, depth }: TreeRenderOptions): void {
  const isDepthValid = depth === undefined || depth >= 1;
  if (!isDepthValid) throw new MemoryStoreError("invalid", `Tree depth must be at least 1, got ${depth}`);
  const isUnderKnown = under === undefined || nodes.some((node) => node.path === under);
  if (!isUnderKnown) throw new MemoryStoreError("not_found", `No tree node "${under}"`);
}

/** Whether the narrowing of `options` shows the node at `path`. */
function isShown(path: string, { under, depth = Number.POSITIVE_INFINITY }: TreeRenderOptions): boolean {
  if (under === undefined) return levelOf(path) < depth;
  if (path === under || isAncestor(path, under)) return true;
  return isAncestor(under, path) && levelOf(path) <= levelOf(under) + depth;
}

function renderLine(node: TreeNode): string {
  const segments = segmentsOf(node.path);
  const indentation = INDENT_UNIT.repeat(segments.length - 1);
  // An empty label would leave "- " with a trailing space; it falls back to the default like an absent one.
  const label = node.label || segments[segments.length - 1];
  const hasDescriptor = node.descriptor !== undefined && node.descriptor !== "";
  return hasDescriptor ? `${indentation}- ${label}${SEPARATOR}${node.descriptor}\n` : `${indentation}- ${label}\n`;
}

/** One line per shown node, in the order of `nodes`; "" when no node is shown. */
export function renderTree(nodes: readonly TreeNode[], options: TreeRenderOptions = {}): string {
  assertValidNodes(nodes);
  assertValidOptions(nodes, options);
  return nodes
    .filter((node) => isShown(node.path, options))
    .map(renderLine)
    .join("");
}
