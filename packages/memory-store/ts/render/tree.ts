/**
 * Renders nodes with one-line descriptors as a nested-bullet tree, in the order given. A node with the path "" is the
 * root: the others are indented below it. Throws `MemoryStoreError`: `invalid` for bad input, `not_found` for an unknown `under`.
 */
import { MemoryStoreError } from "../util.ts";

export interface TreeNode {
  /** '/'-separated non-empty segments, e.g. "work/projects", or "" for the root; unique within one call. */
  path: string;
  /** Default, also for "": the last segment of `path`. The root needs one. */
  label?: string;
  descriptor?: string;
}

export interface TreeRenderOptions {
  /** Show only this node, its ancestors and its descendants; the indents stay. */
  under?: string;
  /** Levels shown below `under`, else from the top: 1 = the direct children, or the one-segment nodes. */
  depth?: number;
}

const INDENT_UNIT = "  ";
const SEPARATOR = " — ";
const LINE_BREAK = /[\r\n]/;

const ROOT_PATH = "";

function segmentsOf(path: string): string[] {
  return path === ROOT_PATH ? [] : path.split("/");
}

function isAncestor(ancestorPath: string, path: string): boolean {
  if (ancestorPath === ROOT_PATH) return path !== ROOT_PATH;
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
    const isUnlabelledRoot = node.path === ROOT_PATH && !node.label;
    if (isUnlabelledRoot) throw new MemoryStoreError("invalid", "The root node of a tree (empty path) needs a label");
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

function isShown(path: string, { under, depth = Number.POSITIVE_INFINITY }: TreeRenderOptions): boolean {
  if (under === undefined) return segmentsOf(path).length <= depth;
  if (path === under || isAncestor(path, under)) return true;
  return isAncestor(under, path) && segmentsOf(path).length <= segmentsOf(under).length + depth;
}

function renderLine(node: TreeNode, hasRoot: boolean): string {
  const segments = segmentsOf(node.path);
  const level = hasRoot ? segments.length : segments.length - 1;
  const indentation = INDENT_UNIT.repeat(level);
  // `||`: an empty label would leave "- " with a trailing space
  const label = node.label || segments[segments.length - 1];
  const hasDescriptor = node.descriptor !== undefined && node.descriptor !== "";
  return hasDescriptor ? `${indentation}- ${label}${SEPARATOR}${node.descriptor}\n` : `${indentation}- ${label}\n`;
}

export function renderTree(nodes: readonly TreeNode[], options: TreeRenderOptions = {}): string {
  assertValidNodes(nodes);
  assertValidOptions(nodes, options);
  const hasRoot = nodes.some((node) => node.path === ROOT_PATH);
  return nodes
    .filter((node) => isShown(node.path, options))
    .map((node) => renderLine(node, hasRoot))
    .join("");
}
