/**
 * The canvas's pure logic: the deterministic layout of the directory tree, folding (which node stands for which at a
 * zoom), the aggregation of imports between the drawn nodes, a selection's import neighbourhood up to N hops, label
 * selection, and the topology signature, labels, parents and sizes of nodes.
 *
 * - No DOM access: canvas.ts owns the DOM, the camera and the drawing and calls in here; tests run without a browser
 * - Imports only types, so nothing of Node or Bun reaches the browser bundle
 * - Layout: nested circle packing. A file is a circle sized by its bytes, a directory the circle enclosing its packed
 *   children plus a padding, so a directory's area shows its weight. Positions depend only on the set of nodes and
 *   their sizes, never on input order or time: a repository opens the same way in every session
 * - Indices: a `CanvasLayout` numbers its nodes by sorted id; folding and aggregation work on those indices
 * - The sibling packing is adapted from d3-hierarchy's packSiblings (ISC; licence text in
 *   ts/visualize/vendor/LICENSE.d3-hierarchy.txt), a front-chain packing after Wang et al. (2006)
 */
import type { FileState } from "../../index.ts";
import { ancestorIds, parentId } from "../client-lib.ts";
import type { MapGraph, MapNode } from "../types.ts";

/** `#RRGGBB` plus an alpha as `rgba(...)`, for the canvas. */
export function withAlpha(hexColor: string, alpha: number): string {
  const channel = (offset: number): number => parseInt(hexColor.slice(offset, offset + 2), 16);
  return `rgba(${channel(1)}, ${channel(3)}, ${channel(5)}, ${alpha})`;
}

/** The node ids and the edges with their kind; equal signatures let a reload keep the layout. */
export function topologySignature(graph: Pick<MapGraph, "nodes" | "edges">): string {
  const nodeIds = graph.nodes.map((node) => node.id).sort();
  const edges = graph.edges.map((edge) => JSON.stringify([edge.kind, edge.source, edge.target])).sort();
  return JSON.stringify([nodeIds, edges]);
}

/** The short name the graph draws beside a node: the last path segment, a directory with its "/". */
export function nodeLabel(node: MapNode): string {
  if (node.path === "") return node.id;
  const name = node.path.slice(node.path.lastIndexOf("/") + 1);
  return node.kind === "directory" ? `${name}/` : name;
}

/** The id of the directory directly holding a node; null for the root directory. */
export function parentIdOf(node: MapNode): string | null {
  return parentId(node.id);
}

/** Per directory id, the number of files anywhere below it. */
export function descendantFileCounts(nodes: readonly MapNode[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const node of nodes) {
    if (node.kind !== "file") continue;
    for (const directoryId of ancestorIds(node.id)) counts.set(directoryId, (counts.get(directoryId) ?? 0) + 1);
  }
  return counts;
}

const FILE_RADIUS = { unknown: 4, min: 2.5, max: 14, perDoubling: 1.4, unitBytes: 512 };
const DIRECTORY_RADIUS = { min: 5, max: 16, perDoubling: 1.5 };

/**
 * A node's drawn radius: a file by its size, a directory by the files below it.
 * Logarithmic, so a lockfile or a generated bundle does not dwarf the rest: 1 KB ≈ 4.7, 10 KB ≈ 8.7, 100 KB ≈ 13.2.
 */
export function nodeRadius(node: MapNode, descendantFiles: number): number {
  if (node.kind === "directory") {
    return Math.min(DIRECTORY_RADIUS.max, DIRECTORY_RADIUS.min + DIRECTORY_RADIUS.perDoubling * Math.log2(1 + descendantFiles));
  }
  if (node.bytes === undefined) return FILE_RADIUS.unknown;
  const radius = FILE_RADIUS.min + FILE_RADIUS.perDoubling * Math.log2(1 + node.bytes / FILE_RADIUS.unitBytes);
  return Math.min(FILE_RADIUS.max, radius);
}

// --- Layout ---------------------------------------------------------------------------

export interface LayoutNode {
  id: string;
  kind: MapNode["kind"];
  state: FileState;
  label: string;
  /** Index of the directory directly holding it; -1 for the root. */
  parent: number;
  children: number[];
  /** 0 for the root. */
  depth: number;
  /** Centre and radius in world units; a directory's circle encloses all of its children's. */
  x: number;
  y: number;
  radius: number;
}

export interface CanvasLayout {
  /** Sorted by id (code units), so indices do not depend on the input's order. */
  nodes: LayoutNode[];
  indexById: Map<string, number>;
  root: number;
  /** Every index, each directory before what it holds. */
  preorder: number[];
  /** The imports edges as node indices, sorted by source, then target. */
  imports: IndexEdge[];
}

export interface IndexEdge {
  source: number;
  target: number;
}

/** Room between a directory's packed children and its circle: a fixed part plus a share of the packed radius. */
const DIRECTORY_PADDING = { base: 3, perRadius: 0.07 };
const EMPTY_DIRECTORY_RADIUS = DIRECTORY_RADIUS.min;

/** The positions of every node of `graph`; equal for an equal set of nodes and sizes whatever their order. */
export function buildLayout(graph: Pick<MapGraph, "nodes" | "edges">): CanvasLayout {
  const sortedNodes = [...graph.nodes].sort((first, second) => compareCodeUnits(first.id, second.id));
  const indexById = new Map(sortedNodes.map((node, index) => [node.id, index]));
  const nodes = sortedNodes.map((node): LayoutNode => ({
    id: node.id,
    kind: node.kind,
    state: node.state,
    label: nodeLabel(node),
    parent: -1,
    children: [],
    depth: 0,
    x: 0,
    y: 0,
    radius: nodeRadius(node, 0),
  }));
  const root = linkParents(sortedNodes, nodes, indexById);
  const preorder = preorderOf(nodes, root);
  packTree(nodes, preorder);
  placeTree(nodes, preorder);
  return { nodes, indexById, root, preorder, imports: importEdges(graph, indexById) };
}

function compareCodeUnits(first: string, second: string): number {
  return first < second ? -1 : first > second ? 1 : 0;
}

/** Sets parent and children; answers the root's index. Fails on a node whose directory is not in the graph. */
function linkParents(sortedNodes: readonly MapNode[], nodes: LayoutNode[], indexById: Map<string, number>): number {
  let root = -1;
  sortedNodes.forEach((node, index) => {
    const parentId = parentIdOf(node);
    if (parentId === null) {
      root = index;
      return;
    }
    const parent = indexById.get(parentId);
    if (parent === undefined) throw new Error(`the graph holds "${node.id}" but not its directory "${parentId}"`);
    nodes[index]!.parent = parent;
    nodes[parent]!.children.push(index);
  });
  if (root === -1) throw new Error("the graph holds no root directory \"/\"");
  return root;
}

function preorderOf(nodes: LayoutNode[], root: number): number[] {
  const preorder: number[] = [];
  const pending = [root];
  while (pending.length > 0) {
    const index = pending.pop()!;
    preorder.push(index);
    const node = nodes[index]!;
    for (const child of node.children) {
      nodes[child]!.depth = node.depth + 1;
      pending.push(child);
    }
  }
  return preorder;
}

/** Bottom up: each directory packs its children around its own centre and takes the enclosing radius. */
function packTree(nodes: LayoutNode[], preorder: readonly number[]): void {
  for (let position = preorder.length - 1; position >= 0; position -= 1) {
    const directory = nodes[preorder[position]!]!;
    if (directory.kind !== "directory") continue;
    if (directory.children.length === 0) {
      directory.radius = EMPTY_DIRECTORY_RADIUS;
      continue;
    }
    // Largest first, ties by id: the big ones settle in the middle and the order never depends on the input.
    const children = directory.children
      .map((index) => nodes[index]!)
      .sort((first, second) => second.radius - first.radius || compareCodeUnits(first.id, second.id));
    const packedRadius = packSiblings(children);
    directory.radius = packedRadius + DIRECTORY_PADDING.base + DIRECTORY_PADDING.perRadius * packedRadius;
  }
}

/** Top down: children's positions relative to their directory become absolute, the root at the origin. */
function placeTree(nodes: LayoutNode[], preorder: readonly number[]): void {
  for (const index of preorder) {
    const node = nodes[index]!;
    for (const child of node.children) {
      nodes[child]!.x += node.x;
      nodes[child]!.y += node.y;
    }
  }
}

function importEdges(graph: Pick<MapGraph, "edges">, indexById: Map<string, number>): IndexEdge[] {
  const edges: IndexEdge[] = [];
  for (const edge of graph.edges) {
    if (edge.kind !== "imports") continue;
    const source = indexById.get(edge.source);
    const target = indexById.get(edge.target);
    if (source === undefined || target === undefined) throw new Error(`the imports edge ${edge.source} → ${edge.target} names a node the graph does not hold`);
    edges.push({ source, target });
  }
  return edges.sort((first, second) => first.source - second.source || first.target - second.target);
}

// --- Sibling packing (front chain) -----------------------------------------------------

interface Circle {
  x: number;
  y: number;
  radius: number;
}

/** A link of the front chain: the circles on the packing's outer boundary, in a ring. */
interface ChainLink {
  circle: Circle;
  next: ChainLink;
  previous: ChainLink;
}

/** Places `circles` (their radius set) tangent to each other without overlap around (0, 0); answers the enclosing radius. */
export function packSiblings(circles: readonly Circle[]): number {
  const [first, second, third] = circles;
  if (first === undefined) return 0;
  first.x = 0;
  first.y = 0;
  if (second === undefined) return first.radius;
  first.x = -second.radius;
  second.x = first.radius;
  second.y = 0;
  if (third !== undefined) packFrontChain(circles, first, second, third);
  return centreOnEnclosure(circles);
}

function packFrontChain(circles: readonly Circle[], first: Circle, second: Circle, third: Circle): void {
  placeTangent(second, first, third);
  const linkA = { circle: first } as ChainLink;
  const linkB = { circle: second } as ChainLink;
  const linkC = { circle: third } as ChainLink;
  linkA.next = linkC.previous = linkB;
  linkB.next = linkA.previous = linkC;
  linkC.next = linkB.previous = linkA;
  let a = linkA;
  let b = linkB;

  placing: for (let index = 3; index < circles.length; index += 1) {
    const circle = circles[index]!;
    placeTangent(a.circle, b.circle, circle);
    // Walk the chain from both sides of a-b at once; the first chain circle the new one overlaps replaces a or b.
    let forward = b.next;
    let backward = a.previous;
    let forwardLength = b.circle.radius;
    let backwardLength = a.circle.radius;
    do {
      if (forwardLength <= backwardLength) {
        if (overlaps(forward.circle, circle)) {
          b = forward;
          a.next = b;
          b.previous = a;
          index -= 1;
          continue placing;
        }
        forwardLength += forward.circle.radius;
        forward = forward.next;
      } else {
        if (overlaps(backward.circle, circle)) {
          a = backward;
          a.next = b;
          b.previous = a;
          index -= 1;
          continue placing;
        }
        backwardLength += backward.circle.radius;
        backward = backward.previous;
      }
    } while (forward !== backward.next);

    const link = { circle, previous: a, next: b } as ChainLink;
    a.next = link;
    b.previous = link;
    b = link;
    // The next circle goes beside the chain pair closest to the origin.
    let closest = a;
    let closestDistance = pairDistanceSquared(a);
    for (let candidate = link.next; candidate !== link; candidate = candidate.next) {
      const distance = pairDistanceSquared(candidate);
      if (distance < closestDistance) {
        closest = candidate;
        closestDistance = distance;
      }
    }
    a = closest;
    b = closest.next;
  }
}

/** Moves `circle` tangent to both `a` and `b`, on the left of the direction a → b. */
function placeTangent(b: Circle, a: Circle, circle: Circle): void {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const distanceSquared = dx * dx + dy * dy;
  if (distanceSquared === 0) {
    circle.x = a.x + circle.radius;
    circle.y = a.y;
    return;
  }
  const reachA = (a.radius + circle.radius) ** 2;
  const reachB = (b.radius + circle.radius) ** 2;
  if (reachA > reachB) {
    const along = (distanceSquared + reachB - reachA) / (2 * distanceSquared);
    const across = Math.sqrt(Math.max(0, reachB / distanceSquared - along * along));
    circle.x = b.x - along * dx - across * dy;
    circle.y = b.y - along * dy + across * dx;
  } else {
    const along = (distanceSquared + reachA - reachB) / (2 * distanceSquared);
    const across = Math.sqrt(Math.max(0, reachA / distanceSquared - along * along));
    circle.x = a.x + along * dx - across * dy;
    circle.y = a.y + along * dy + across * dx;
  }
}

const OVERLAP_TOLERANCE = 1e-6;

function overlaps(first: Circle, second: Circle): boolean {
  const reach = first.radius + second.radius - OVERLAP_TOLERANCE;
  const dx = second.x - first.x;
  const dy = second.y - first.y;
  return reach > 0 && reach * reach > dx * dx + dy * dy;
}

/** Squared distance from the origin of the point between a chain link's circle and the next one's. */
function pairDistanceSquared(link: ChainLink): number {
  const a = link.circle;
  const b = link.next.circle;
  const radiusSum = a.radius + b.radius;
  const x = (a.x * b.radius + b.x * a.radius) / radiusSum;
  const y = (a.y * b.radius + b.y * a.radius) / radiusSum;
  return x * x + y * y;
}

/** Shifts the circles so their bounding box's centre is the origin; answers the radius enclosing them all from there. */
function centreOnEnclosure(circles: readonly Circle[]): number {
  let left = Infinity;
  let right = -Infinity;
  let top = Infinity;
  let bottom = -Infinity;
  for (const circle of circles) {
    left = Math.min(left, circle.x - circle.radius);
    right = Math.max(right, circle.x + circle.radius);
    top = Math.min(top, circle.y - circle.radius);
    bottom = Math.max(bottom, circle.y + circle.radius);
  }
  const centreX = (left + right) / 2;
  const centreY = (top + bottom) / 2;
  let enclosingRadius = 0;
  for (const circle of circles) {
    circle.x -= centreX;
    circle.y -= centreY;
    enclosingRadius = Math.max(enclosingRadius, Math.hypot(circle.x, circle.y) + circle.radius);
  }
  return enclosingRadius;
}

// --- Folding and aggregated edges ---------------------------------------------------------

/**
 * Per node index, the index of the node drawn for it: itself when every directory above it is open, else the
 * outermost directory above it that is folded (the nearest folded ancestor whose own ancestors are all open).
 */
export function representatives(layout: CanvasLayout, isOpen: (directory: number) => boolean): Int32Array {
  const representative = new Int32Array(layout.nodes.length);
  for (const index of layout.preorder) {
    const parent = layout.nodes[index]!.parent;
    if (parent === -1) representative[index] = index;
    else if (representative[parent] !== parent) representative[index] = representative[parent]!;
    else representative[index] = isOpen(parent) ? index : parent;
  }
  return representative;
}

/** The directories in the order they open while zooming in, each with the scale from which it is open. */
export interface OpeningOrder {
  directories: number[];
  /** Ascending, one per directory. */
  scales: Float64Array;
}

/** Each directory opens at the scale that draws its circle `openingRadius(directory)` large (screen px). */
export function openingOrder(layout: CanvasLayout, openingRadius: (directory: LayoutNode) => number): OpeningOrder {
  const openings = layout.nodes
    .map((node, index) => ({ index, scale: openingRadius(node) / node.radius, kind: node.kind }))
    .filter((opening) => opening.kind === "directory")
    .sort((first, second) => first.scale - second.scale || first.index - second.index);
  return { directories: openings.map((opening) => opening.index), scales: Float64Array.from(openings, (opening) => opening.scale) };
}

/** How many directories of `order` are open at `scale`: as the open set only grows with the scale, it names the set. */
export function openedCount(order: OpeningOrder, scale: number): number {
  let low = 0;
  let high = order.scales.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (order.scales[middle]! <= scale) low = middle + 1;
    else high = middle;
  }
  return low;
}

export interface AggregatedEdge {
  source: number;
  target: number;
  /** How many imports between files it stands for. */
  count: number;
}

/** One edge per ordered pair of distinct representatives, counting the imports between what they stand for. */
export function aggregateEdges(edges: readonly IndexEdge[], representative: Int32Array): AggregatedEdge[] {
  const byPair = new Map<number, AggregatedEdge>();
  const nodeCount = representative.length;
  for (const edge of edges) {
    const source = representative[edge.source]!;
    const target = representative[edge.target]!;
    if (source === target) continue;
    const key = source * nodeCount + target;
    const aggregated = byPair.get(key);
    if (aggregated) aggregated.count += 1;
    else byPair.set(key, { source, target, count: 1 });
  }
  return [...byPair.values()];
}

// --- Import neighbourhood ------------------------------------------------------------------------

/** Per node index, what it imports and what imports it. */
export interface ImportAdjacency {
  imported: number[][];
  importers: number[][];
}

export function importAdjacency(nodeCount: number, edges: readonly IndexEdge[]): ImportAdjacency {
  const imported = Array.from({ length: nodeCount }, (): number[] => []);
  const importers = Array.from({ length: nodeCount }, (): number[] => []);
  for (const edge of edges) {
    imported[edge.source]!.push(edge.target);
    importers[edge.target]!.push(edge.source);
  }
  return { imported, importers };
}

/** "imports": the origin depends on it; "importedBy": it depends on the origin; "both": reached either way. */
export type NeighbourDirection = "imports" | "importedBy" | "both";

export interface Neighbour {
  /** The fewest hops along imports in one direction from the origin; 1 for a direct import or importer. */
  hops: number;
  direction: NeighbourDirection;
}

/** An import on a shortest path from the origin; `hops` is its far end's distance. */
export interface NeighbourhoodEdge extends IndexEdge {
  direction: "imports" | "importedBy";
  hops: number;
}

export interface Neighbourhood {
  /** The origin node and, for a directory, everything below it: it stands for its files. */
  origin: ReadonlySet<number>;
  /** Every node outside the origin within the hop limit. */
  reached: Map<number, Neighbour>;
  /** Ordered by hops, so a budget that keeps the first ones keeps the nearest. */
  edges: NeighbourhoodEdge[];
}

/**
 * The nodes up to `maxHops` imports away from `origin`, following imports only outwards (what it depends on) or only
 * inwards (what depends on it), never mixed: a sibling that merely shares a dependency is not reached.
 */
export function neighbourhood(layout: CanvasLayout, adjacency: ImportAdjacency, origin: number, maxHops: number): Neighbourhood {
  const originNodes = subtreeOf(layout, origin);
  const importsWalk = breadthFirst(originNodes, adjacency.imported, maxHops, "imports");
  const importedByWalk = breadthFirst(originNodes, adjacency.importers, maxHops, "importedBy");
  const reached = new Map<number, Neighbour>();
  for (const [index, hops] of importsWalk.hops) reached.set(index, { hops, direction: "imports" });
  for (const [index, hops] of importedByWalk.hops) {
    const viaImports = reached.get(index);
    reached.set(index, viaImports ? { hops: Math.min(hops, viaImports.hops), direction: "both" } : { hops, direction: "importedBy" });
  }
  const edges = [...importsWalk.edges, ...importedByWalk.edges].sort((first, second) => first.hops - second.hops);
  return { origin: originNodes, reached, edges };
}

function subtreeOf(layout: CanvasLayout, root: number): Set<number> {
  const subtree = new Set<number>();
  const pending = [root];
  while (pending.length > 0) {
    const index = pending.pop()!;
    subtree.add(index);
    pending.push(...layout.nodes[index]!.children);
  }
  return subtree;
}

interface Walk {
  hops: Map<number, number>;
  edges: NeighbourhoodEdge[];
}

/** Breadth first along `next`; every edge into a node at its shortest distance is kept, edges as imports point. */
function breadthFirst(start: ReadonlySet<number>, next: readonly number[][], maxHops: number, direction: NeighbourhoodEdge["direction"]): Walk {
  const hops = new Map<number, number>();
  const edges: NeighbourhoodEdge[] = [];
  let frontier = [...start];
  for (let distance = 1; distance <= maxHops && frontier.length > 0; distance += 1) {
    const nextFrontier: number[] = [];
    for (const from of frontier) {
      for (const to of next[from]!) {
        if (start.has(to)) continue;
        const known = hops.get(to);
        if (known === undefined) {
          hops.set(to, distance);
          nextFrontier.push(to);
        } else if (known !== distance) continue;
        const edge = direction === "imports" ? { source: from, target: to } : { source: to, target: from };
        edges.push({ ...edge, direction, hops: distance });
      }
    }
    frontier = nextFrontier;
  }
  return { hops, edges };
}

// --- Labels ------------------------------------------------------------------------------------

export interface LabelBox {
  left: number;
  top: number;
  width: number;
  height: number;
  /** Higher wins a conflict; equal priorities are decided by `key`. */
  priority: number;
  key: string;
}

const LABEL_GRID_CELL = 96;

/** The boxes to draw: by priority (then key), each one that overlaps none taken before it. */
export function selectLabels<Box extends LabelBox>(candidates: readonly Box[]): Box[] {
  const ordered = [...candidates].sort((first, second) => second.priority - first.priority || compareCodeUnits(first.key, second.key));
  const taken: Box[] = [];
  const cells = new Map<string, Box[]>();
  for (const box of ordered) {
    const cellKeys = gridCellsOf(box);
    const isFree = cellKeys.every((cellKey) => !(cells.get(cellKey) ?? []).some((other) => boxesOverlap(box, other)));
    if (!isFree) continue;
    taken.push(box);
    for (const cellKey of cellKeys) {
      const cell = cells.get(cellKey);
      if (cell) cell.push(box);
      else cells.set(cellKey, [box]);
    }
  }
  return taken;
}

function gridCellsOf(box: LabelBox): string[] {
  const keys: string[] = [];
  const firstColumn = Math.floor(box.left / LABEL_GRID_CELL);
  const lastColumn = Math.floor((box.left + box.width) / LABEL_GRID_CELL);
  const firstRow = Math.floor(box.top / LABEL_GRID_CELL);
  const lastRow = Math.floor((box.top + box.height) / LABEL_GRID_CELL);
  for (let column = firstColumn; column <= lastColumn; column += 1) {
    for (let row = firstRow; row <= lastRow; row += 1) keys.push(`${column},${row}`);
  }
  return keys;
}

export function boxesOverlap(first: LabelBox, second: LabelBox): boolean {
  const isApartHorizontally = first.left + first.width <= second.left || second.left + second.width <= first.left;
  const isApartVertically = first.top + first.height <= second.top || second.top + second.height <= first.top;
  return !isApartHorizontally && !isApartVertically;
}
