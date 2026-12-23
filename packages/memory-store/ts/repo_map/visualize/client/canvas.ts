/**
 * The centre canvas (region `#canvas`): the repository as nested circles on an infinite canvas with semantic zoom,
 * its legend (which doubles as the state filter), the imports switch, the fit control and focus mode.
 *
 * - Own Canvas2D renderer: force-graph missed 60 fps with semantic zoom at a large TypeScript monorepo's size (about 6,300 nodes)
 *   and its layout was neither stable nor order independent. Draws only on demand (one frame per change), culls what
 *   lies outside the view and batches circles and edges per colour
 * - Layout: canvas-lib.ts's circle packing, computed once per topology; a reload with the same nodes and edges keeps
 *   the layout and the camera and only takes the new states
 * - Semantic zoom: a directory is open while its circle is drawn at least `OPEN_RADIUS_PX` large; a folded directory
 *   stands for everything below it (`refold`). Because the open set only grows with the zoom, its size identifies it
 *   and folding reruns only when that count changes
 * - Imports fold coarser than nodes: a directory's imports resolve to its content only once its children lie
 *   `EDGE_CHILD_SPACING_PX` apart on screen, else they end at the directory's circle; one weighted edge per pair.
 *   A frame draws at most `EDGE_BUDGET` of them (heaviest first). Long lines are what a frame cannot afford in number
 * - Highlight: the selection (else the hovered node) shows what it imports (filled arrowheads, ring on the circle) and
 *   what imports it (open arrowheads, ring just outside), in two colours named in the legend; a selection dims
 *   everything else. A directory stands for the files below it. No dashes: SwiftShader rasterises dashed lines and
 *   rings so slowly that a hub's neighbourhood took 50-100 ms a frame. The highlight's imports are aggregated at
 *   the node fold, so a neighbour folded in a cluster lights up the cluster
 * - Focus mode: only the selection's neighbourhood up to `focusHops` (canvas-lib.ts `neighbourhood`) and the
 *   directories around it are drawn and hit; the view fits it into the rows the controls and the legend leave free.
 *   The layout never changes, so leaving focus mode or clearing the selection shows the whole map as it was
 * - Highlighted imports are capped per direction at `HIGHLIGHT_EDGE_BUDGET`, nearest hops first, so a hub's
 *   neighbourhood stays in the hundreds of lines; the highlight is recomputed only when the fold, the origin, the hop
 *   count or the filter changes, never per frame
 * - Labels are drawn in screen space at a fixed size, chosen by `selectLabels` so they never overlap
 * - Driven only by app events: `repository` forgets the layout and camera; `graph` lays out or updates the states;
 *   `selection` marks the node and, unless the canvas itself selected it, moves the camera to it; `theme` re-reads
 *   the colours. A click on a node is `app.select(id, "canvas")`, on empty canvas `app.select(null, "canvas")`
 * - Wheel with Ctrl held is never handled (page zoom is the browser's); F fits outside text fields, without modifiers
 */
import type { FileState } from "../../index.ts";
import { STATE_COLORS, STATE_LABELS, STATE_ORDER } from "../client-lib.ts";
import type { MapGraph } from "../types.ts";
import type { ExplorerApp, ExplorerEvent } from "./app.ts";
import {
  type AggregatedEdge,
  type CanvasLayout,
  type ImportAdjacency,
  type IndexEdge,
  type LabelBox,
  type LayoutNode,
  type Neighbourhood,
  type NeighbourDirection,
  aggregateEdges,
  buildLayout,
  importAdjacency,
  neighbourhood,
  type OpeningOrder,
  openedCount,
  openingOrder,
  representatives,
  selectLabels,
  topologySignature,
  withAlpha,
} from "./canvas-lib.ts";
import { $, insertHtml } from "./dom.ts";

// --- Constants ---------------------------------------------------------------------

/** A directory opens into its files and subdirectories once its circle is drawn this large (radius, CSS px). */
const OPEN_RADIUS_PX = 170;
/** A directory's imports resolve to its content once its children lie this far apart on screen (CSS px, on average). */
const EDGE_CHILD_SPACING_PX = 50;
/** At most this many edges a frame outside the highlight: the heaviest, so the structure stays. */
const EDGE_BUDGET = 1500;
/** At most this many highlighted edges a frame per direction: the nearest hops first. */
const HIGHLIGHT_EDGE_BUDGET = 300;
/** Opacity of what lies outside the selection's neighbourhood. */
const DIMMED_ALPHA = 0.16;
/** While a selection dims the map, its other edges are only context: the heaviest this many. */
const DIMMED_EDGE_BUDGET = 400;
const FOCUS_HOPS = { initial: 1, min: 1, max: 6 };
/** Fitting focus mode widens the frame to the clusters folded at its zoom at most this often. */
const FOCUS_FIT_ROUNDS = 4;
/** What imports the selection is ringed this far outside its circle (CSS px), so a node reached both ways shows two rings. */
const IMPORTER_RING_OFFSET_PX = 2.5;
const FIT_PADDING_PX = 28;
/** Zooming out stops at this share of the fitted scale; zooming in at a fixed scale (world units are CSS px at 1). */
const MIN_SCALE_OF_FIT = 0.4;
const MAX_SCALE = 40;
const WHEEL_ZOOM_PER_PIXEL = 0.0015;
const WHEEL_LINE_PIXELS = 16;
/** A press that moves farther than this is a drag, not a click. */
const CLICK_TOLERANCE_PX = 4;
const HIT_PADDING_PX = 3;
/** An open directory is hit on its ring within this distance, or on its label. */
const RING_HIT_BAND_PX = 6;
const CAMERA_ANIMATION_MS = 450;
/** A node the camera moves to: its directory (or itself, if a directory) fills this share of the view. */
const FOCUS_SHARE_OF_VIEW = 0.42;
/** ...and a file is drawn at least this large (radius, CSS px). */
const FOCUS_MIN_FILE_RADIUS_PX = 6;
/** Circles drawn smaller than this are drawn as squares: much cheaper, indistinguishable at that size. */
const TINY_RADIUS_PX = 1.5;
/** Width grows with the imports an edge stands for; lines up to `thinMax` are drawn at `base` in one path. */
const EDGE_WIDTH_PX = { base: 0.6, perDoubling: 0.5, max: 3.5, thinMax: 1.2, highlightedMin: 1.6 };
const ARROW = { lengthPx: 6, minEdgeLengthPx: 24, outlinePx: 1.4 };
const RING_WIDTH_PX = { directory: 1.2, folded: 1.2, neighbour: 1.6, selected: 2.4 };
const FOLDED_ALPHA = { fill: 0.22, ring: 0.75 };
const OPEN_RING_ALPHA = 0.45;
const LABEL = {
  font: `Outfit, system-ui, -apple-system, "Segoe UI", sans-serif`,
  directorySizePx: 13,
  fileSizePx: 11.5,
  heightFactor: 1.25,
  haloPx: 3,
  gapPx: 3,
  /** Nodes drawn smaller than these get no label unless highlighted. */
  minFileRadiusPx: 3.5,
  minFoldedRadiusPx: 6,
  /** Boxes are compared this much larger, so two labels never touch. */
  marginPx: 2,
};
const LABEL_PRIORITY = { selected: 4e9, hovered: 3e9, neighbour: 2e9, directory: 1e6 };

// --- State ------------------------------------------------------------------------------

interface Camera {
  /** The world point at the view's centre. */
  x: number;
  y: number;
  /** CSS px per world unit. */
  scale: number;
}

interface CameraAnimation {
  from: Camera;
  to: Camera;
  startTime: number;
}

/** What the current zoom and filter draw: computed by `refold`, read by every frame. */
interface FoldedView {
  openDirectoryCount: number;
  edgeOpenDirectoryCount: number;
  representative: Int32Array;
  /** Aggregated over the edge fold, heaviest first: an end may be an open directory. */
  edges: AggregatedEdge[];
  files: number[];
  foldedDirectories: number[];
  openDirectories: number[];
}

/** Bits of `Highlight.roles`: what a drawn node is to the highlight's origin. */
const ROLE = { origin: 1, imports: 2, importedBy: 4, context: 8 } as const;
const DIRECTION_ROLES: Record<NeighbourDirection, number> = {
  imports: ROLE.imports,
  importedBy: ROLE.importedBy,
  both: ROLE.imports | ROLE.importedBy,
};

/** The hovered or selected node's neighbourhood as one folded view draws it. */
interface Highlight {
  /** The drawn node it starts from; -1 for none. */
  origin: number;
  neighbourhood: Neighbourhood | null;
  view: FoldedView;
  /** Per node index, `ROLE` bits of the drawn nodes; open directories around them are `context`. */
  roles: Uint8Array;
  /** Aggregated between drawn nodes, nearest hops first. */
  importsEdges: AggregatedEdge[];
  importedByEdges: AggregatedEdge[];
  /** A selection dims what has no role; in focus mode that is not drawn at all. */
  isDimming: boolean;
  isFocused: boolean;
  /** What a frame draws and hit-tests: the view's lists, less what focus mode hides. */
  files: number[];
  foldedDirectories: number[];
  openDirectories: number[];
}

interface ThemeColors {
  background: string;
  label: string;
  importsEdge: string;
  clusterFill: string;
  selectedRing: string;
  selectionImports: string;
  selectionImporters: string;
}

interface DrawnLabel extends LabelBox {
  index: number;
  text: string;
  font: string;
  textX: number;
  textY: number;
}

let app: ExplorerApp;
let region: HTMLElement;
let surface: HTMLCanvasElement;
let context: CanvasRenderingContext2D;
let themeColors: ThemeColors;

let layout: CanvasLayout | null = null;
let signature = "";
/** When each directory opens for nodes and for edges; edges never open before nodes. */
let nodeOpening: OpeningOrder = { directories: [], scales: new Float64Array() };
let edgeOpening: OpeningOrder = nodeOpening;
let isNodeShown = new Uint8Array();
let shownImports: IndexEdge[] = [];
let view: FoldedView | null = null;
let highlight: Highlight | null = null;
/** Built from the imports the filter shows; a neighbourhood is cached until origin, hops or adjacency change. */
let adjacency: ImportAdjacency = { imported: [], importers: [] };
let neighbourhoodCache: { origin: number; hops: number; adjacency: ImportAdjacency; result: Neighbourhood } | null = null;
let isFocusMode = false;
let focusHops = FOCUS_HOPS.initial;

let camera: Camera = { x: 0, y: 0, scale: 1 };
let animation: CameraAnimation | null = null;
let isFitPending = false;
let isInitialPlacementPending = false;
let viewWidth = 0;
let viewHeight = 0;

const hiddenStates = new Set<FileState>();
let areImportsShown = true;
let hoveredIndex = -1;
let drawnLabels: DrawnLabel[] = [];
const textWidthCache = new Map<string, number>();
let isFrameRequested = false;

// --- Mount and events ----------------------------------------------------------------------

export function mountCanvas(canvasRegion: HTMLElement, explorerApp: ExplorerApp): void {
  app = explorerApp;
  region = canvasRegion;
  insertHtml(
    region,
    `<canvas class="canvas-surface"></canvas>` +
      `<div class="canvas-controls">` +
      `<button class="canvas-control" type="button" data-action="fit" title="Fit the map into view (F)">Fit</button>` +
      `<button class="canvas-control" type="button" data-action="imports" aria-pressed="true" title="Show or hide imports">Imports</button>` +
      `<div class="canvas-focus" role="group" aria-label="Focus on the selection">` +
      `<button class="canvas-focus-toggle" type="button" data-action="focus" aria-pressed="false" title="Show only the selection's imports and importers up to the hop count">Focus</button>` +
      `<button class="canvas-focus-step" type="button" data-action="fewer-hops" aria-label="Fewer hops">−</button>` +
      `<span class="canvas-focus-hops" aria-live="polite"></span>` +
      `<button class="canvas-focus-step" type="button" data-action="more-hops" aria-label="More hops">+</button>` +
      `</div>` +
      `</div>` +
      `<div class="canvas-overlay"><div class="canvas-legend"></div>` +
      `<div class="canvas-hint">Drag to pan · Scroll to zoom · F to fit · Click a node to read</div></div>`,
  );
  surface = $(".canvas-surface", region) as HTMLCanvasElement;
  context = surface.getContext("2d")!;
  themeColors = readThemeColors();
  buildLegend();
  showFocusControl();
  bindControls();
  bindPointer();
  document.addEventListener("keydown", handleKey);
  new ResizeObserver(fitSurfaceToRegion).observe(region);
  fitSurfaceToRegion();
  app.subscribe(handleEvent);
  if (app.state.graph !== null) showDocument(app.state.graph);
}

function handleEvent(event: ExplorerEvent): void {
  if (event.kind === "repository") clearCanvas();
  else if (event.kind === "graph" && app.state.graph !== null) showDocument(app.state.graph);
  else if (event.kind === "selection") showSelection(event.source !== "canvas");
  else if (event.kind === "theme") {
    themeColors = readThemeColors();
    requestFrame();
  }
}

// --- Document ------------------------------------------------------------------------------------

function clearCanvas(): void {
  layout = null;
  isInitialPlacementPending = false;
  signature = "";
  view = null;
  highlight = null;
  neighbourhoodCache = null;
  animation = null;
  hoveredIndex = -1;
  drawnLabels = [];
  requestFrame();
}

/** A new topology is laid out anew; the same one keeps layout and camera and takes the new states. */
function showDocument(graph: MapGraph): void {
  const newSignature = topologySignature(graph);
  if (layout !== null && newSignature === signature) {
    for (const node of graph.nodes) {
      const index = layout.indexById.get(node.id);
      if (index !== undefined) layout.nodes[index]!.state = node.state;
    }
  } else {
    const isFirstLayout = layout === null;
    layout = buildLayout(graph);
    nodeOpening = openingOrder(layout, () => OPEN_RADIUS_PX);
    edgeOpening = openingOrder(layout, (directory) => Math.max(OPEN_RADIUS_PX, EDGE_CHILD_SPACING_PX * Math.sqrt(directory.children.length)));
    hoveredIndex = -1;
    if (isFirstLayout) placeInitialCamera();
  }
  signature = newSignature;
  applyFilter();
}

/** A deep link's selection is framed (in focus mode with its neighbourhood); otherwise the whole map. */
function placeInitialCamera(): void {
  const selectedIndex = selectedLayoutIndex();
  if (selectedIndex === -1 || isFocusMode) fitCamera(false);
  else if (viewWidth === 0) isInitialPlacementPending = true;
  else moveCameraTo(selectedIndex, false);
}

/** Which nodes pass the legend's state filter, and the imports between shown files. */
function applyFilter(): void {
  if (layout === null) return;
  const { nodes, preorder } = layout;
  const shownFileCounts = new Int32Array(nodes.length);
  isNodeShown = new Uint8Array(nodes.length);
  for (let position = preorder.length - 1; position >= 0; position -= 1) {
    const index = preorder[position]!;
    const node = nodes[index]!;
    const isStateShown = !hiddenStates.has(node.state);
    if (node.kind === "file") shownFileCounts[index] = isStateShown ? 1 : 0;
    isNodeShown[index] = isStateShown || shownFileCounts[index]! > 0 ? 1 : 0;
    if (node.parent !== -1) shownFileCounts[node.parent] = shownFileCounts[node.parent]! + shownFileCounts[index]!;
  }
  shownImports = layout.imports.filter((edge) => isNodeShown[edge.source] === 1 && isNodeShown[edge.target] === 1);
  adjacency = importAdjacency(nodes.length, shownImports);
  view = null;
  requestFrame();
}

/** Per node index, 1 for the root and the first `openCount` directories of `order`. */
function openDirectoryFlags(currentLayout: CanvasLayout, order: OpeningOrder, openCount: number): Uint8Array {
  const flags = new Uint8Array(currentLayout.nodes.length);
  for (let rank = 0; rank < openCount; rank += 1) flags[order.directories[rank]!] = 1;
  flags[currentLayout.root] = 1;
  return flags;
}

/** Folds the tree for the current zoom: who stands for whom, the aggregated edges and the lists every frame draws. */
function refold(currentLayout: CanvasLayout, openCount: number, edgeOpenCount: number): FoldedView {
  const flags = openDirectoryFlags(currentLayout, nodeOpening, openCount);
  const representative = representatives(currentLayout, (directory) => flags[directory] === 1);
  const edgeFlags = openDirectoryFlags(currentLayout, edgeOpening, edgeOpenCount);
  const edgeRepresentative = representatives(currentLayout, (directory) => edgeFlags[directory] === 1);
  const folded: FoldedView = {
    openDirectoryCount: openCount,
    edgeOpenDirectoryCount: edgeOpenCount,
    representative,
    edges: heaviestFirst(aggregateEdges(shownImports, edgeRepresentative)),
    files: [],
    foldedDirectories: [],
    openDirectories: [],
  };
  for (const index of currentLayout.preorder) {
    if (representative[index] !== index || isNodeShown[index] !== 1) continue;
    const node = currentLayout.nodes[index]!;
    if (node.kind === "file") folded.files.push(index);
    else if (flags[index] === 1) folded.openDirectories.push(index);
    else folded.foldedDirectories.push(index);
  }
  return folded;
}

/** By count, descending; ties keep their order, so the edges a frame's budget keeps do not flicker. */
function heaviestFirst(edges: AggregatedEdge[]): AggregatedEdge[] {
  return edges.sort((first, second) => second.count - first.count);
}

function currentView(currentLayout: CanvasLayout): FoldedView {
  const openCount = openedCount(nodeOpening, camera.scale);
  const edgeOpenCount = openedCount(edgeOpening, camera.scale);
  const isUnchanged = view !== null && view.openDirectoryCount === openCount && view.edgeOpenDirectoryCount === edgeOpenCount;
  if (!isUnchanged) view = refold(currentLayout, openCount, edgeOpenCount);
  return view!;
}

// --- Selection and highlight --------------------------------------------------------------------

function selectedLayoutIndex(): number {
  const selectedId = app.state.selectedId;
  if (layout === null || selectedId === null) return -1;
  return layout.indexById.get(selectedId) ?? -1;
}

function showSelection(isCameraMoved: boolean): void {
  const selectedIndex = selectedLayoutIndex();
  if (isCameraMoved && selectedIndex !== -1) {
    if (isFocusMode) fitFocus(true);
    else moveCameraTo(selectedIndex, true);
  }
  requestFrame();
}

function isFocusActive(): boolean {
  return isFocusMode && selectedLayoutIndex() !== -1;
}

function currentNeighbourhood(origin: number, hops: number): Neighbourhood {
  const cache = neighbourhoodCache;
  if (cache !== null && cache.origin === origin && cache.hops === hops && cache.adjacency === adjacency) return cache.result;
  const result = neighbourhood(layout!, adjacency, origin, hops);
  neighbourhoodCache = { origin, hops, adjacency, result };
  return result;
}

/** The highlight of the selection (dimming the rest), else of the hovered node; focus mode widens it to `focusHops`. */
function currentHighlight(currentLayout: CanvasLayout, folded: FoldedView): Highlight {
  const selectedIndex = selectedLayoutIndex();
  const isDimming = selectedIndex !== -1;
  const originNode = isDimming ? selectedIndex : hoveredIndex;
  const isFocused = isFocusActive();
  const around = originNode === -1 ? null : currentNeighbourhood(originNode, isFocused ? focusHops : 1);
  const isCached =
    highlight !== null && highlight.view === folded && highlight.neighbourhood === around &&
    highlight.isDimming === isDimming && highlight.isFocused === isFocused;
  if (!isCached) highlight = buildHighlight(currentLayout, folded, originNode, around, isDimming, isFocused);
  return highlight!;
}

function buildHighlight(
  currentLayout: CanvasLayout,
  folded: FoldedView,
  originNode: number,
  around: Neighbourhood | null,
  isDimming: boolean,
  isFocused: boolean,
): Highlight {
  const { representative } = folded;
  const roles = new Uint8Array(currentLayout.nodes.length);
  const lists = { files: folded.files, foldedDirectories: folded.foldedDirectories, openDirectories: folded.openDirectories };
  if (around === null) {
    return { origin: -1, neighbourhood: null, view: folded, roles, importsEdges: [], importedByEdges: [], isDimming, isFocused, ...lists };
  }
  for (const index of around.origin) roles[representative[index]!] |= ROLE.origin;
  for (const [index, neighbour] of around.reached) roles[representative[index]!] |= DIRECTION_ROLES[neighbour.direction];
  markContext(currentLayout, roles);
  const edgesOf = (direction: "imports" | "importedBy"): IndexEdge[] => around.edges.filter((edge) => edge.direction === direction);
  const hasRole = (index: number): boolean => roles[index] !== 0;
  return {
    origin: representative[originNode]!,
    neighbourhood: around,
    view: folded,
    roles,
    importsEdges: aggregateEdges(edgesOf("imports"), representative),
    importedByEdges: aggregateEdges(edgesOf("importedBy"), representative),
    isDimming,
    isFocused,
    ...(isFocused
      ? { files: lists.files.filter(hasRole), foldedDirectories: lists.foldedDirectories.filter(hasRole), openDirectories: lists.openDirectories.filter(hasRole) }
      : lists),
  };
}

/** Marks every directory above a node with a role as `context`, so focus mode keeps the circles around it. */
function markContext(currentLayout: CanvasLayout, roles: Uint8Array): void {
  const withRole: number[] = [];
  roles.forEach((role, index) => {
    if (role !== 0) withRole.push(index);
  });
  for (const index of withRole) {
    for (let parent = currentLayout.nodes[index]!.parent; parent !== -1 && (roles[parent]! & ROLE.context) === 0; parent = currentLayout.nodes[parent]!.parent) {
      roles[parent] |= ROLE.context;
    }
  }
}

// --- Camera -------------------------------------------------------------------------------------------

function fitScale(): number {
  if (layout === null || viewWidth === 0) return 1;
  const root = layout.nodes[layout.root]!;
  return Math.max(Number.MIN_VALUE, (Math.min(viewWidth, viewHeight) - 2 * FIT_PADDING_PX) / (2 * root.radius));
}

function clampScale(scale: number): number {
  return Math.min(MAX_SCALE, Math.max(fitScale() * MIN_SCALE_OF_FIT, scale));
}

/** Fits the whole map, or in focus mode the selection's neighbourhood. */
function fitCamera(isAnimated: boolean): void {
  if (layout === null) return;
  if (viewWidth === 0) {
    isFitPending = true;
    return;
  }
  if (isFocusActive()) {
    fitFocus(isAnimated);
    return;
  }
  const root = layout.nodes[layout.root]!;
  setCamera({ x: root.x, y: root.y, scale: fitScale() }, isAnimated);
}

/**
 * Frames the selection and everything its focus neighbourhood reaches; a selection without neighbours as usual.
 * At the fitted zoom some of them fold into larger clusters, so the frame is widened to those until it holds.
 */
function fitFocus(isAnimated: boolean): void {
  const selectedIndex = selectedLayoutIndex();
  if (layout === null || viewWidth === 0 || selectedIndex === -1) return;
  const { reached } = currentNeighbourhood(selectedIndex, focusHops);
  if (reached.size === 0) {
    moveCameraTo(selectedIndex, isAnimated);
    return;
  }
  const framedNodes = [selectedIndex, ...reached.keys()];
  let frame = cameraFraming(framedNodes);
  for (let round = 0; round < FOCUS_FIT_ROUNDS; round += 1) {
    const flags = openDirectoryFlags(layout, nodeOpening, openedCount(nodeOpening, frame.scale));
    const representative = representatives(layout, (directory) => flags[directory] === 1);
    const widened = cameraFraming([...new Set(framedNodes.map((index) => representative[index]!))]);
    if (widened.scale >= frame.scale) break;
    frame = widened;
  }
  setCamera(frame, isAnimated);
}

/** The view's rows no overlay covers: below the controls, above the legend and hint (CSS px from the view's top). */
function unobstructedRows(): { top: number; bottom: number } {
  const controls = $(".canvas-controls", region);
  const overlay = $(".canvas-overlay", region);
  return { top: controls.offsetTop + controls.offsetHeight, bottom: overlay.offsetTop };
}

/** The camera that fits the circles of these nodes into the view, clear of the controls and the legend. */
function cameraFraming(indices: readonly number[]): Camera {
  let left = Infinity;
  let right = -Infinity;
  let top = Infinity;
  let bottom = -Infinity;
  for (const index of indices) {
    const node = layout!.nodes[index]!;
    left = Math.min(left, node.x - node.radius);
    right = Math.max(right, node.x + node.radius);
    top = Math.min(top, node.y - node.radius);
    bottom = Math.max(bottom, node.y + node.radius);
  }
  const rows = unobstructedRows();
  const framedHeight = Math.max(rows.bottom - rows.top, viewHeight / 2);
  const widthScale = (viewWidth - 2 * FIT_PADDING_PX) / (right - left);
  const heightScale = (framedHeight - 2 * FIT_PADDING_PX) / (bottom - top);
  const scale = clampScale(Math.min(widthScale, heightScale));
  // The world centre of the nodes lands on the centre of the free rows, not of the view
  const framedCentreOffsetPx = (rows.top + rows.bottom) / 2 - viewHeight / 2;
  return { x: (left + right) / 2, y: (top + bottom) / 2 - framedCentreOffsetPx / scale, scale };
}

/** Centres a node at a zoom where it is drawn: its directory is open and it fills a fair share of the view. */
function moveCameraTo(index: number, isAnimated: boolean): void {
  if (layout === null || viewWidth === 0) return;
  const node = layout.nodes[index]!;
  const framed = node.kind === "file" && node.parent !== -1 ? layout.nodes[node.parent]! : node;
  const viewShare = (FOCUS_SHARE_OF_VIEW * Math.min(viewWidth, viewHeight)) / framed.radius;
  const scaleOpeningParent = node.parent === -1 ? 0 : (OPEN_RADIUS_PX * 1.05) / layout.nodes[node.parent]!.radius;
  const scaleShowingFile = node.kind === "file" ? FOCUS_MIN_FILE_RADIUS_PX / node.radius : 0;
  const scale = clampScale(Math.max(viewShare, scaleOpeningParent, scaleShowingFile));
  setCamera({ x: node.x, y: node.y, scale }, isAnimated);
}

function setCamera(target: Camera, isAnimated: boolean): void {
  animation = isAnimated ? { from: { ...camera }, to: target, startTime: performance.now() } : null;
  if (!isAnimated) camera = target;
  requestFrame();
}

/** Moves the camera along the running animation; scale is interpolated in log space, so zooming feels even. */
function advanceAnimation(now: number): void {
  if (animation === null) return;
  const progress = Math.min(1, (now - animation.startTime) / CAMERA_ANIMATION_MS);
  const eased = 1 - (1 - progress) ** 3;
  const { from, to } = animation;
  camera = {
    x: from.x + (to.x - from.x) * eased,
    y: from.y + (to.y - from.y) * eased,
    scale: from.scale * (to.scale / from.scale) ** eased,
  };
  if (progress === 1) animation = null;
}

function zoomAround(screenX: number, screenY: number, factor: number): void {
  const anchorX = camera.x + (screenX - viewWidth / 2) / camera.scale;
  const anchorY = camera.y + (screenY - viewHeight / 2) / camera.scale;
  const scale = clampScale(camera.scale * factor);
  camera = {
    x: anchorX - (screenX - viewWidth / 2) / scale,
    y: anchorY - (screenY - viewHeight / 2) / scale,
    scale,
  };
  requestFrame();
}

function toScreenX(worldX: number): number {
  return (worldX - camera.x) * camera.scale + viewWidth / 2;
}

function toScreenY(worldY: number): number {
  return (worldY - camera.y) * camera.scale + viewHeight / 2;
}

// --- Input -----------------------------------------------------------------------------------------------

function bindControls(): void {
  $(".canvas-controls", region).addEventListener("click", (event) => {
    const control = (event.target as Element).closest<HTMLElement>("[data-action]");
    if (control?.dataset.action === "fit") fitCamera(true);
    if (control?.dataset.action === "imports") {
      areImportsShown = !areImportsShown;
      control.setAttribute("aria-pressed", String(areImportsShown));
      requestFrame();
    }
    if (control?.dataset.action === "focus") setFocus(!isFocusMode, focusHops);
    if (control?.dataset.action === "fewer-hops") setFocus(isFocusMode, focusHops - 1);
    if (control?.dataset.action === "more-hops") setFocus(isFocusMode, focusHops + 1);
  });
  $(".canvas-legend", region).addEventListener("click", (event) => {
    const toggle = (event.target as Element).closest<HTMLElement>("[data-state]");
    if (!toggle) return;
    const state = toggle.dataset.state as FileState;
    const isNowShown = hiddenStates.has(state);
    if (isNowShown) hiddenStates.delete(state);
    else hiddenStates.add(state);
    toggle.setAttribute("aria-pressed", String(isNowShown));
    applyFilter();
  });
}

/** Entering focus mode or changing its hops fits the view to the neighbourhood; leaving it keeps the camera. */
function setFocus(isOn: boolean, hops: number): void {
  const clampedHops = Math.min(FOCUS_HOPS.max, Math.max(FOCUS_HOPS.min, hops));
  const isFitNeeded = isOn && (!isFocusMode || clampedHops !== focusHops);
  isFocusMode = isOn;
  focusHops = clampedHops;
  showFocusControl();
  if (isFitNeeded) fitFocus(true);
  requestFrame();
}

function showFocusControl(): void {
  $(".canvas-focus-toggle", region).setAttribute("aria-pressed", String(isFocusMode));
  $(".canvas-focus-hops", region).textContent = `${focusHops} ${focusHops === 1 ? "hop" : "hops"}`;
  ($("[data-action=fewer-hops]", region) as HTMLButtonElement).disabled = focusHops === FOCUS_HOPS.min;
  ($("[data-action=more-hops]", region) as HTMLButtonElement).disabled = focusHops === FOCUS_HOPS.max;
}

function buildLegend(): void {
  const states = STATE_ORDER.map(
    (state) =>
      `<button class="canvas-legend-item" type="button" data-state="${state}" aria-pressed="true" title="Show or hide ${STATE_LABELS[state].toLowerCase()} nodes">` +
      `<span class="canvas-swatch state-${state}"></span>${STATE_LABELS[state]}</button>`,
  );
  const kinds = [
    `<span class="canvas-legend-item"><span class="canvas-shape file"></span>File</span>`,
    `<span class="canvas-legend-item"><span class="canvas-shape directory"></span>Directory</span>`,
    `<span class="canvas-legend-item"><span class="canvas-edge-line"></span>Imports</span>`,
    `<span class="canvas-legend-item"><span class="canvas-edge-line selection-imports"></span>Selection imports</span>`,
    `<span class="canvas-legend-item"><span class="canvas-edge-line selection-importers"></span>Imports the selection</span>`,
  ];
  insertHtml($(".canvas-legend", region), [states, kinds].map((items) => `<div class="canvas-legend-row">${items.join("")}</div>`).join(""));
}

interface Press {
  pointerId: number;
  startX: number;
  startY: number;
  cameraAtStart: Camera;
  isDrag: boolean;
}

function bindPointer(): void {
  let press: Press | null = null;
  surface.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    animation = null;
    press = { pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, cameraAtStart: { ...camera }, isDrag: false };
    surface.setPointerCapture(event.pointerId);
  });
  surface.addEventListener("pointermove", (event) => {
    if (press === null || press.pointerId !== event.pointerId) {
      hover(event);
      return;
    }
    const dx = event.clientX - press.startX;
    const dy = event.clientY - press.startY;
    if (!press.isDrag && Math.hypot(dx, dy) <= CLICK_TOLERANCE_PX) return;
    press.isDrag = true;
    surface.classList.add("is-dragging");
    camera = { ...press.cameraAtStart, x: press.cameraAtStart.x - dx / camera.scale, y: press.cameraAtStart.y - dy / camera.scale };
    requestFrame();
  });
  const release = (event: PointerEvent, isClick: boolean): void => {
    if (press === null || press.pointerId !== event.pointerId) return;
    const wasDrag = press.isDrag;
    press = null;
    surface.classList.remove("is-dragging");
    if (isClick && !wasDrag) click(event);
  };
  surface.addEventListener("pointerup", (event) => release(event, true));
  surface.addEventListener("pointercancel", (event) => release(event, false));
  surface.addEventListener("pointerleave", () => setHovered(-1));
  surface.addEventListener("wheel", wheel, { passive: false });
}

/** Wheel without Ctrl zooms around the pointer; with Ctrl it is left to the browser's page zoom. */
function wheel(event: WheelEvent): void {
  if (event.ctrlKey) return;
  event.preventDefault();
  animation = null;
  const deltaPixels = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? event.deltaY * WHEEL_LINE_PIXELS : event.deltaY;
  const bounds = surface.getBoundingClientRect();
  zoomAround(event.clientX - bounds.left, event.clientY - bounds.top, Math.exp(-deltaPixels * WHEEL_ZOOM_PER_PIXEL));
}

function isTextField(target: EventTarget | null): boolean {
  return target instanceof Element && target.closest("input, textarea, select, [contenteditable]") !== null;
}

function handleKey(event: KeyboardEvent): void {
  const hasModifier = event.ctrlKey || event.altKey || event.metaKey || event.shiftKey;
  const isFitKey = event.key === "f" || event.key === "F";
  const isCanvasShown = layout !== null && region.clientWidth > 0;
  if (!isFitKey || hasModifier || isTextField(event.target) || !isCanvasShown) return;
  event.preventDefault();
  fitCamera(true);
}

function click(event: PointerEvent): void {
  const bounds = surface.getBoundingClientRect();
  const index = hitTest(event.clientX - bounds.left, event.clientY - bounds.top);
  app.select(index === -1 ? null : layout!.nodes[index]!.id, "canvas");
}

function hover(event: PointerEvent): void {
  const bounds = surface.getBoundingClientRect();
  setHovered(hitTest(event.clientX - bounds.left, event.clientY - bounds.top));
}

function setHovered(index: number): void {
  if (index === hoveredIndex) return;
  hoveredIndex = index;
  surface.classList.toggle("is-pointing", index !== -1);
  requestFrame();
}

/** The drawn node under a view point: a label, then a file, a folded directory, an open directory's ring; -1 for none. */
function hitTest(screenX: number, screenY: number): number {
  if (layout === null || view === null) return -1;
  const drawn = highlight?.view === view ? highlight : view;
  const label = drawnLabels.find((box) => screenX >= box.left && screenX <= box.left + box.width && screenY >= box.top && screenY <= box.top + box.height);
  if (label) return label.index;
  const worldX = camera.x + (screenX - viewWidth / 2) / camera.scale;
  const worldY = camera.y + (screenY - viewHeight / 2) / camera.scale;
  const padding = HIT_PADDING_PX / camera.scale;
  const distanceTo = (node: LayoutNode): number => Math.hypot(node.x - worldX, node.y - worldY);
  const nodes = layout.nodes;
  const file = drawn.files.find((index) => distanceTo(nodes[index]!) <= nodes[index]!.radius + padding);
  if (file !== undefined) return file;
  const folded = drawn.foldedDirectories.find((index) => distanceTo(nodes[index]!) <= nodes[index]!.radius + padding);
  if (folded !== undefined) return folded;
  const ringBand = RING_HIT_BAND_PX / camera.scale;
  const ringsHit = drawn.openDirectories.filter((index) => index !== layout!.root && Math.abs(distanceTo(nodes[index]!) - nodes[index]!.radius) <= ringBand);
  return ringsHit.reduce((deepest, index) => (deepest === -1 || nodes[index]!.depth > nodes[deepest]!.depth ? index : deepest), -1);
}

// --- Drawing ----------------------------------------------------------------------------------------------

function cssVariable(name: string): string {
  return getComputedStyle(document.body).getPropertyValue(name).trim();
}

function readThemeColors(): ThemeColors {
  const regionStyle = getComputedStyle(region);
  return {
    background: cssVariable("--graph-bg"),
    label: cssVariable("--node-label"),
    importsEdge: cssVariable("--imports-edge"),
    clusterFill: cssVariable("--cluster-fill"),
    selectedRing: cssVariable("--selected-ring"),
    selectionImports: regionStyle.getPropertyValue("--canvas-selection-imports").trim(),
    selectionImporters: regionStyle.getPropertyValue("--canvas-selection-importers").trim(),
  };
}

/** The backing store follows the region's size and the device pixel ratio; a hidden region draws nothing. */
function fitSurfaceToRegion(): void {
  viewWidth = region.clientWidth;
  viewHeight = region.clientHeight;
  surface.width = Math.round(viewWidth * devicePixelRatio);
  surface.height = Math.round(viewHeight * devicePixelRatio);
  if (isFitPending && viewWidth > 0) {
    isFitPending = false;
    fitCamera(false);
  }
  if (isInitialPlacementPending && viewWidth > 0) {
    isInitialPlacementPending = false;
    placeInitialCamera();
  }
  drawFrame(performance.now());
}

function requestFrame(): void {
  if (isFrameRequested) return;
  isFrameRequested = true;
  requestAnimationFrame((now) => {
    isFrameRequested = false;
    drawFrame(now);
  });
}

function drawFrame(now: number): void {
  advanceAnimation(now);
  if (animation !== null) requestFrame();
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.fillStyle = themeColors.background;
  context.fillRect(0, 0, surface.width, surface.height);
  drawnLabels = [];
  if (layout === null || viewWidth === 0) return;
  const folded = currentView(layout);
  const shown = currentHighlight(layout, folded);

  const pixelRatio = devicePixelRatio;
  context.setTransform(
    pixelRatio * camera.scale, 0, 0, pixelRatio * camera.scale,
    pixelRatio * (viewWidth / 2 - camera.x * camera.scale), pixelRatio * (viewHeight / 2 - camera.y * camera.scale),
  );
  const visible = visibleWorldBounds();
  const isVisible = (node: LayoutNode): boolean => circleIntersects(node, visible);
  const openDirectories = shown.openDirectories.filter((index) => isVisible(layout!.nodes[index]!));
  const foldedDirectories = shown.foldedDirectories.filter((index) => isVisible(layout!.nodes[index]!));
  const files = shown.files.filter((index) => isVisible(layout!.nodes[index]!));
  const currentLayout = layout;

  drawDimmable(shown, openDirectories, (indices) => drawOpenDirectories(currentLayout, indices));
  drawDimmable(shown, foldedDirectories, (indices) => drawFoldedDirectories(currentLayout, indices));
  if (areImportsShown) {
    if (!shown.isFocused) {
      context.globalAlpha = shown.isDimming ? DIMMED_ALPHA : 1;
      const budget = shown.isDimming ? DIMMED_EDGE_BUDGET : EDGE_BUDGET;
      drawEdges(layout, folded.edges, visible, { color: themeColors.importsEdge, budget, isHighlighted: false, hasOpenArrows: false });
      context.globalAlpha = 1;
    }
    drawEdges(layout, shown.importsEdges, visible, { color: themeColors.selectionImports, budget: HIGHLIGHT_EDGE_BUDGET, isHighlighted: true, hasOpenArrows: false });
    drawEdges(layout, shown.importedByEdges, visible, { color: themeColors.selectionImporters, budget: HIGHLIGHT_EDGE_BUDGET, isHighlighted: true, hasOpenArrows: true });
  }
  drawDimmable(shown, files, (indices) => drawFiles(currentLayout, indices));
  drawRings(layout, shown, [...files, ...foldedDirectories]);
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  drawLabels(layout, { openDirectories, foldedDirectories, files }, shown);
}

/** Draws the nodes without a role faint while a selection dims, then the rest at full strength. */
function drawDimmable(shown: Highlight, indices: readonly number[], draw: (indices: readonly number[]) => void): void {
  if (!shown.isDimming) {
    draw(indices);
    return;
  }
  context.globalAlpha = DIMMED_ALPHA;
  draw(indices.filter((index) => shown.roles[index] === 0));
  context.globalAlpha = 1;
  draw(indices.filter((index) => shown.roles[index] !== 0));
}

interface WorldBounds {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

function visibleWorldBounds(): WorldBounds {
  const halfWidth = viewWidth / 2 / camera.scale;
  const halfHeight = viewHeight / 2 / camera.scale;
  return { left: camera.x - halfWidth, right: camera.x + halfWidth, top: camera.y - halfHeight, bottom: camera.y + halfHeight };
}

function circleIntersects(node: LayoutNode, bounds: WorldBounds): boolean {
  return node.x + node.radius >= bounds.left && node.x - node.radius <= bounds.right && node.y + node.radius >= bounds.top && node.y - node.radius <= bounds.bottom;
}

/** One path per state: filling or stroking it once is far cheaper than per circle. */
function pathsByState(): Record<FileState, Path2D> {
  return { stale: new Path2D(), check: new Path2D(), unexplored: new Path2D(), current: new Path2D() };
}

function addCircle(path: Path2D, node: LayoutNode): void {
  const tinyRadius = TINY_RADIUS_PX / camera.scale;
  if (node.radius < tinyRadius) {
    path.rect(node.x - node.radius, node.y - node.radius, 2 * node.radius, 2 * node.radius);
    return;
  }
  path.moveTo(node.x + node.radius, node.y);
  path.arc(node.x, node.y, node.radius, 0, 2 * Math.PI);
}

/** Open directories: a faint disc per nesting level, so depth shows, and a ring in the directory's state colour. */
function drawOpenDirectories(currentLayout: CanvasLayout, indices: readonly number[]): void {
  const discsByDepth = new Map<number, Path2D>();
  const rings = pathsByState();
  for (const index of indices) {
    const node = currentLayout.nodes[index]!;
    const disc = discsByDepth.get(node.depth) ?? new Path2D();
    discsByDepth.set(node.depth, disc);
    addCircle(disc, node);
    addCircle(rings[node.state], node);
  }
  context.fillStyle = themeColors.clusterFill;
  for (const disc of discsByDepth.values()) context.fill(disc);
  context.lineWidth = RING_WIDTH_PX.directory / camera.scale;
  for (const state of STATE_ORDER) {
    if (hiddenStates.has(state)) continue;
    context.strokeStyle = withAlpha(STATE_COLORS[state], OPEN_RING_ALPHA);
    context.stroke(rings[state]);
  }
}

/** Folded directories: a tinted disc in the directory's state colour, its area the weight of what it holds. */
function drawFoldedDirectories(currentLayout: CanvasLayout, indices: readonly number[]): void {
  const discs = pathsByState();
  for (const index of indices) addCircle(discs[currentLayout.nodes[index]!.state], currentLayout.nodes[index]!);
  context.lineWidth = RING_WIDTH_PX.folded / camera.scale;
  for (const state of STATE_ORDER) {
    context.fillStyle = withAlpha(STATE_COLORS[state], FOLDED_ALPHA.fill);
    context.fill(discs[state]);
    context.strokeStyle = withAlpha(STATE_COLORS[state], FOLDED_ALPHA.ring);
    context.stroke(discs[state]);
  }
}

function drawFiles(currentLayout: CanvasLayout, indices: readonly number[]): void {
  const discs = pathsByState();
  for (const index of indices) addCircle(discs[currentLayout.nodes[index]!.state], currentLayout.nodes[index]!);
  for (const state of STATE_ORDER) {
    context.fillStyle = STATE_COLORS[state];
    context.fill(discs[state]);
  }
}

function edgeWidthPx(count: number): number {
  return Math.min(EDGE_WIDTH_PX.max, EDGE_WIDTH_PX.base + EDGE_WIDTH_PX.perDoubling * Math.log2(count));
}

interface EdgeStyle {
  color: string;
  /** At most this many edges in view are drawn, the first ones of the list. */
  budget: number;
  /** Drawn at least `EDGE_WIDTH_PX.highlightedMin` wide. */
  isHighlighted: boolean;
  /** Outlined arrowheads instead of filled ones; dashes would be the obvious style but cost several frames each. */
  hasOpenArrows: boolean;
}

/**
 * Aggregated imports from circle edge to circle edge. Thin lines share one path; a wide line is stroked on its own,
 * since a wide translucent path of many crossing lines costs several times as much to raster.
 */
function drawEdges(currentLayout: CanvasLayout, edges: readonly AggregatedEdge[], visible: WorldBounds, style: EdgeStyle): void {
  const thinLines = new Path2D();
  const arrows = new Path2D();
  const { color, budget, isHighlighted } = style;
  context.strokeStyle = color;
  let drawnCount = 0;
  for (const edge of edges) {
    if (drawnCount === budget) break;
    const source = currentLayout.nodes[edge.source]!;
    const target = currentLayout.nodes[edge.target]!;
    const isOffView =
      Math.max(source.x, target.x) < visible.left || Math.min(source.x, target.x) > visible.right ||
      Math.max(source.y, target.y) < visible.top || Math.min(source.y, target.y) > visible.bottom;
    if (isOffView) continue;
    drawnCount += 1;
    const widthPx = isHighlighted ? Math.max(EDGE_WIDTH_PX.highlightedMin, edgeWidthPx(edge.count)) : edgeWidthPx(edge.count);
    if (widthPx <= EDGE_WIDTH_PX.thinMax) {
      addEdge(thinLines, arrows, source, target);
      continue;
    }
    const wideLine = new Path2D();
    addEdge(wideLine, arrows, source, target);
    context.lineWidth = widthPx / camera.scale;
    context.stroke(wideLine);
  }
  context.lineWidth = EDGE_WIDTH_PX.base / camera.scale;
  context.stroke(thinLines);
  if (style.hasOpenArrows) {
    context.lineWidth = ARROW.outlinePx / camera.scale;
    context.stroke(arrows);
    return;
  }
  context.fillStyle = color;
  context.fill(arrows);
}

function addEdge(lines: Path2D, arrows: Path2D, source: LayoutNode, target: LayoutNode): void {
  const dx = target.x - source.x;
  const dy = target.y - source.y;
  const length = Math.hypot(dx, dy);
  if (length <= source.radius + target.radius) return;
  const unitX = dx / length;
  const unitY = dy / length;
  const endX = target.x - unitX * target.radius;
  const endY = target.y - unitY * target.radius;
  lines.moveTo(source.x + unitX * source.radius, source.y + unitY * source.radius);
  lines.lineTo(endX, endY);
  if ((length - source.radius - target.radius) * camera.scale < ARROW.minEdgeLengthPx) return;
  const arrowLength = ARROW.lengthPx / camera.scale;
  const halfWidth = arrowLength / 2;
  arrows.moveTo(endX, endY);
  arrows.lineTo(endX - unitX * arrowLength - unitY * halfWidth, endY - unitY * arrowLength + unitX * halfWidth);
  arrows.lineTo(endX - unitX * arrowLength + unitY * halfWidth, endY - unitY * arrowLength - unitX * halfWidth);
  arrows.closePath();
}


/**
 * The selection (or hover) ring, and on the drawn nodes it reaches a ring per direction: on the circle for what it
 * imports, just outside for what imports it. Dashed rings would read better but cost tens of ms with hundreds of them.
 */
function drawRings(currentLayout: CanvasLayout, shown: Highlight, drawnNodes: readonly number[]): void {
  const { origin, roles } = shown;
  const importsRings = new Path2D();
  const importersRings = new Path2D();
  const importerOffset = IMPORTER_RING_OFFSET_PX / camera.scale;
  for (const index of drawnNodes) {
    if (index === origin) continue;
    const node = currentLayout.nodes[index]!;
    if ((roles[index]! & ROLE.imports) !== 0) addCircle(importsRings, node);
    if ((roles[index]! & ROLE.importedBy) !== 0) addCircle(importersRings, { ...node, radius: node.radius + importerOffset });
  }
  context.lineWidth = RING_WIDTH_PX.neighbour / camera.scale;
  context.strokeStyle = themeColors.selectionImports;
  context.stroke(importsRings);
  context.strokeStyle = themeColors.selectionImporters;
  context.stroke(importersRings);
  if (origin === -1) return;
  context.strokeStyle = themeColors.selectedRing;
  const originRing = new Path2D();
  addCircle(originRing, currentLayout.nodes[origin]!);
  context.lineWidth = (origin === hoveredIndex && selectedLayoutIndex() === -1 ? RING_WIDTH_PX.neighbour : RING_WIDTH_PX.selected) / camera.scale;
  context.stroke(originRing);
}

interface VisibleNodes {
  openDirectories: readonly number[];
  foldedDirectories: readonly number[];
  files: readonly number[];
}

/** Labels in screen space at a fixed size: candidates by importance, then only those that overlap no better one. */
function drawLabels(currentLayout: CanvasLayout, visibleNodes: VisibleNodes, shown: Highlight): void {
  const { origin, roles } = shown;
  const candidates: DrawnLabel[] = [];
  const emphasis = (index: number): number => {
    if (index === origin) return index === hoveredIndex && selectedLayoutIndex() === -1 ? LABEL_PRIORITY.hovered : LABEL_PRIORITY.selected;
    if (index === hoveredIndex) return LABEL_PRIORITY.hovered;
    return (roles[index]! & (ROLE.imports | ROLE.importedBy)) !== 0 ? LABEL_PRIORITY.neighbour : 0;
  };
  // Dimmed nodes go unlabelled: faint text reads poorly and text is a large share of a frame's raster time.
  const isDimmed = (index: number): boolean => shown.isDimming && roles[index] === 0 && index !== hoveredIndex;
  const directoryFont = `600 ${LABEL.directorySizePx}px ${LABEL.font}`;
  const fileFont = `400 ${LABEL.fileSizePx}px ${LABEL.font}`;
  for (const index of visibleNodes.openDirectories) {
    if (index === currentLayout.root || isDimmed(index)) continue;
    const node = currentLayout.nodes[index]!;
    const screenRadius = node.radius * camera.scale;
    const top = toScreenY(node.y) - screenRadius + LABEL.gapPx * 2;
    candidates.push(labelBox(index, node.label, directoryFont, LABEL.directorySizePx, toScreenX(node.x), top, LABEL_PRIORITY.directory + screenRadius + emphasis(index)));
  }
  for (const index of visibleNodes.foldedDirectories) {
    const node = currentLayout.nodes[index]!;
    const screenRadius = node.radius * camera.scale;
    const priority = emphasis(index);
    if ((screenRadius < LABEL.minFoldedRadiusPx && priority === 0) || isDimmed(index)) continue;
    const top = toScreenY(node.y) - (LABEL.directorySizePx * LABEL.heightFactor) / 2;
    candidates.push(labelBox(index, node.label, directoryFont, LABEL.directorySizePx, toScreenX(node.x), top, LABEL_PRIORITY.directory + screenRadius + priority));
  }
  for (const index of visibleNodes.files) {
    const node = currentLayout.nodes[index]!;
    const screenRadius = node.radius * camera.scale;
    const priority = emphasis(index);
    if ((screenRadius < LABEL.minFileRadiusPx && priority === 0) || isDimmed(index)) continue;
    const top = toScreenY(node.y) + screenRadius + LABEL.gapPx;
    candidates.push(labelBox(index, node.label, fileFont, LABEL.fileSizePx, toScreenX(node.x), top, screenRadius + priority));
  }
  drawnLabels = selectLabels(candidates);
  context.textAlign = "center";
  context.textBaseline = "top";
  context.lineJoin = "round";
  context.lineWidth = LABEL.haloPx;
  context.strokeStyle = themeColors.background;
  for (const label of drawnLabels) {
    context.font = label.font;
    context.strokeText(label.text, label.textX, label.textY);
    context.fillStyle = label.index === origin ? themeColors.selectedRing : themeColors.label;
    context.fillText(label.text, label.textX, label.textY);
  }
}

function labelBox(index: number, text: string, font: string, sizePx: number, centreX: number, top: number, priority: number): DrawnLabel {
  const width = textWidth(text, font);
  const height = sizePx * LABEL.heightFactor;
  return {
    index,
    text,
    font,
    textX: centreX,
    textY: top,
    key: text + "\u0000" + String(index),
    priority,
    left: centreX - width / 2 - LABEL.marginPx,
    top: top - LABEL.marginPx,
    width: width + 2 * LABEL.marginPx,
    height: height + 2 * LABEL.marginPx,
  };
}

function textWidth(text: string, font: string): number {
  const cacheKey = font + "\u0000" + text;
  const cached = textWidthCache.get(cacheKey);
  if (cached !== undefined) return cached;
  context.font = font;
  const width = context.measureText(text).width;
  textWidthCache.set(cacheKey, width);
  return width;
}
