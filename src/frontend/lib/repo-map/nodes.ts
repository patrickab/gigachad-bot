// What the app and the repo-map explorer share of a map's nodes: ids, states and their colours, escaping, an order that ignores the locale.
// The explorer (packages/memory-store/ts/repo_map/visualize) imports the modules of this folder: nothing here may need the app or a package.
// Partly adapted from OpenWiki's src/visualize/client-lib.ts (MIT; licence text in packages/memory-store/ts/repo_map/visualize/vendor/LICENSE.openwiki.txt).
import type { FileState } from "./types"

export const ROOT_ID = "/";

export function directoryId(directoryPath: string): string {
  return directoryPath === "" ? ROOT_ID : `${directoryPath}/`;
}

/** The id of the directory directly holding `id` (a node id or a path); null for the root. */
export function parentId(id: string): string | null {
  if (id === ROOT_ID) return null;
  const path = id.endsWith("/") ? id.slice(0, -1) : id;
  const lastSlash = path.lastIndexOf("/");
  return lastSlash < 0 ? ROOT_ID : path.slice(0, lastSlash + 1);
}

/** The directories above `id`, outermost first; [] for the root. */
export function ancestorIds(id: string): string[] {
  const ancestors: string[] = [];
  for (let ancestor = parentId(id); ancestor !== null; ancestor = parentId(ancestor)) ancestors.unshift(ancestor);
  return ancestors;
}

/** What needs attention first. */
export const STATE_ORDER: readonly FileState[] = ["stale", "check", "unexplored", "current"];

export const STATE_COLORS: Readonly<Record<FileState, string>> = {
  stale: "#E5534B",
  check: "#E0A63E",
  unexplored: "#8A94A6",
  current: "#4CB782",
};

export const STATE_LABELS: Readonly<Record<FileState, string>> = {
  stale: "Stale",
  check: "Check",
  unexplored: "Unexplored",
  current: "Current",
};

const HTML_ESCAPES: Record<string, string> = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

/** Safe as HTML text and as a quoted attribute value. */
export function escapeHtml(value: string): string {
  return value.replace(/[&<>"']/g, (character) => HTML_ESCAPES[character] ?? character);
}

/** Orders two strings by their code units: -1, 0 or 1. */
export function compareCodeUnits(left: string, right: string): number {
  if (left === right) return 0;
  return left < right ? -1 : 1;
}
