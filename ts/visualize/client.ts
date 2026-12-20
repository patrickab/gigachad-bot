/**
 * The viewer page's DOM and canvas code, the entry of the browser bundle: start page, graph, legend, filter, index, reader and reload.
 *
 * - Pure logic (filter, signature, colours, the reader's HTML, fragments, start entries) lives in client-lib.ts; this file
 *   only wires it to the DOM
 * - Data: `window.REPO_MAP_STATIC` (static copy, never fetches) or `./api/repositories` and `./api/graph?repository=<name>`
 * - The view follows `location.hash` (`route`); each view change bumps `viewGeneration`, and every async result checks it,
 *   so nothing of a left view is shown and the reload loop of a left repository ends
 * - Start page: each available repository's graph loads on its own and fills its entry when it arrives
 * - Graph view: everything of a repository starts anew on entry; served, it fetches the graph again in a loop that pauses
 *   max(1 s, 10 × the fetch's duration) and shows an answer only when its text differs from the last one
 * - ForceGraph, marked and DOMPurify are globals of the vendored classic scripts, declared below; nothing of Node or Bun
 * - Layout stays put: filter, search and the imports control only toggle visibility, and a reload re-feeds the graph data
 *   only when the topology signature changed; render nodes are kept per id, so surviving nodes keep their positions
 * - Layout clusters by directory: contains links are short and strong, imports long and weak, and a cluster force pulls
 *   each node towards its directory; a faint disc behind each directory shows its group. A file's size sets its radius
 *   (nodeRadius of client-lib.ts)
 * - The parse error pill is created here, next to the live pill, and shows the document's parseErrorFileCount when not 0
 * - Sized for ~1,100 nodes and ~4,100 edges: lookups by id through maps, theme colours read once per theme, no particles,
 *   no per-frame gradients, labels only for the hovered or selected neighbourhood, the index built once per document
 * - Adapted from OpenWiki's src/visualize/client.ts (MIT; licence text in ts/visualize/vendor/LICENSE.openwiki.txt)
 */
import type { FileState, KnownRepository } from "../index.ts";
import {
  type GraphLoad,
  STATE_COLORS,
  STATE_LABELS,
  STATE_ORDER,
  descendantFileCounts,
  escapeHtml,
  matchesFilter,
  nodeLabel,
  nodeRadius,
  parentIdOf,
  parseErrorNotice,
  readerHtml,
  repositoryEntryHtml,
  repositoryOfFragment,
  summarizeGraph,
  topologySignature,
} from "./client-lib.ts";
import type { MapEdge, MapGraph, MapNode, StaticDocument } from "./types.ts";

// --- Render model -----------------------------------------------------------

/** A force-graph node, kept per id across reloads so its position survives. */
interface GraphNode {
  id: string;
  kind: MapNode["kind"];
  state: FileState;
  label: string;
  radius: number;
  /** The directory directly holding it; null for the root. The cluster force pulls the node towards it. */
  parent: GraphNode | null;
  /** Passes the search and the state filter. */
  isShown: boolean;
  /** Set by force-graph once simulated. */
  x?: number;
  y?: number;
  vx?: number;
  vy?: number;
}

/** A custom d3 force: called every tick with the cooling alpha, handed the nodes on (re)start. */
interface Force {
  (alpha: number): void;
  initialize?(nodes: GraphNode[]): void;
}

/** The parts of d3's link and many-body forces this page tunes. */
interface TunableForce {
  strength(value: number | ((item: never) => number)): TunableForce;
  distance?(value: (link: GraphLink) => number): TunableForce;
}

/** A force-graph link; force-graph replaces the id endpoints by their node objects when it ingests the data. */
interface GraphLink {
  kind: MapEdge["kind"];
  source: string | GraphNode;
  target: string | GraphNode;
}

interface GraphData {
  nodes: GraphNode[];
  links: GraphLink[];
}

// --- Globals of the vendored scripts (ts/visualize/vendor) ------------------

/** The subset of the force-graph API this page uses; every setter returns the instance. */
interface ForceGraphInstance {
  (element: HTMLElement): ForceGraphInstance;
  backgroundColor(color: string): ForceGraphInstance;
  nodeRelSize(size: number): ForceGraphInstance;
  nodeVal(accessor: (node: GraphNode) => number): ForceGraphInstance;
  nodeVisibility(accessor: (node: GraphNode) => boolean): ForceGraphInstance;
  nodeCanvasObjectMode(mode: () => string): ForceGraphInstance;
  nodeCanvasObject(paint: (node: GraphNode, context: CanvasRenderingContext2D, scale: number) => void): ForceGraphInstance;
  nodePointerAreaPaint(paint: (node: GraphNode, color: string, context: CanvasRenderingContext2D) => void): ForceGraphInstance;
  linkVisibility(accessor: (link: GraphLink) => boolean): ForceGraphInstance;
  linkColor(accessor: (link: GraphLink) => string): ForceGraphInstance;
  linkWidth(accessor: (link: GraphLink) => number): ForceGraphInstance;
  linkLineDash(accessor: (link: GraphLink) => number[] | null): ForceGraphInstance;
  linkDirectionalArrowLength(accessor: (link: GraphLink) => number): ForceGraphInstance;
  linkDirectionalArrowRelPos(position: number): ForceGraphInstance;
  onNodeClick(handler: (node: GraphNode) => void): ForceGraphInstance;
  onNodeHover(handler: (node: GraphNode | null) => void): ForceGraphInstance;
  width(width: number): ForceGraphInstance;
  height(height: number): ForceGraphInstance;
  pauseAnimation(): ForceGraphInstance;
  resumeAnimation(): ForceGraphInstance;
  zoomToFit(durationMs: number, paddingPx: number): ForceGraphInstance;
  onEngineStop(handler: () => void): ForceGraphInstance;
  graphData(data: GraphData): ForceGraphInstance;
  onRenderFramePre(paint: (context: CanvasRenderingContext2D, scale: number) => void): ForceGraphInstance;
  d3Force(name: string): TunableForce;
  d3Force(name: string, force: Force): ForceGraphInstance;
  d3ReheatSimulation(): ForceGraphInstance;
}

declare const ForceGraph: () => ForceGraphInstance;

declare const marked: {
  parse(markdown: string): string;
  setOptions(options: { gfm: boolean; breaks: boolean }): void;
};

/** Strips scripts, event handlers and unsafe URL schemes from HTML before it is inserted. */
declare const DOMPurify: {
  sanitize(dirty: string): string;
};

// --- Constants and state -----------------------------------------------------

const NODE_REL_SIZE = 4;
const POINTER_AREA_PADDING = 2;
const IMPORTS_ARROW_LENGTH = 3;
const CONTAINS_LINE_DASH = [1.5, 2];
const LINK_WIDTH = { contains: 0.5, imports: 0.6, highlighted: 1.6 };
/** Repulsion grows with a node's radius, so large files and directories claim room. */
const CHARGE = { base: -40, perRadius: -14 };
/** A contained node sits just outside its directory; imports barely pull, so they never tear a directory apart. */
const LINK = { containsGap: 6, containsStrength: 0.7, importsDistance: 80, importsStrength: 0.006 };
/** Extra pull of every node towards its directory, per tick, scaled by the simulation's alpha. */
const CLUSTER_PULL = 0.25;
/** A directory's cluster shade reaches this far past its farthest direct member. */
const CLUSTER_PADDING = 4;
const FIT_DURATION_MS = 600;
const FIT_PADDING_PX = 40;
const TOAST_DURATION_MS = 1800;
const GRAPH_WIDTH_KEY = "repo-map-graph-width";
const GRAPH_COLLAPSED_KEY = "repo-map-graph-collapsed";
const THEME_KEY = "repo-map-theme";
const MIN_RELOAD_PAUSE_MS = 1000;
const RELOAD_PAUSE_PER_FETCH_DURATION = 10;

/** Colours of the canvas that follow the theme; read from the stylesheet once per theme. */
interface ThemeColors {
  graphBackground: string;
  label: string;
  containsEdge: string;
  importsEdge: string;
  clusterFill: string;
  clusterRing: string;
  highlightedEdge: string;
  selectedRing: string;
}

let documentGraph: MapGraph = { repository: "", nodes: [], edges: [], parseErrorFileCount: 0 };
let mapNodeById = new Map<string, MapNode>();
const renderNodeById = new Map<string, GraphNode>();
let linksByNodeId = new Map<string, GraphLink[]>();
let indexRowById = new Map<string, HTMLElement>();
let graphInstance: ForceGraphInstance | null = null;
let lastSignature = "";
let hasFittedView = false;
let themeColors: ThemeColors;

let selectedId: string | null = null;
let hoveredId: string | null = null;
const highlightedNodeIds = new Set<string>();
const highlightedLinks = new Set<GraphLink>();

const filter = { query: "", states: new Set<FileState>(STATE_ORDER) };
let areImportsShown = true;

/** Bumped on every view change; an async result of an older generation belongs to a left view. */
let viewGeneration = 0;

type WindowWithStaticDocument = Window & { REPO_MAP_STATIC?: StaticDocument };
const staticDocument = (window as WindowWithStaticDocument).REPO_MAP_STATIC;

// --- DOM helpers -------------------------------------------------------------

const $ = (selector: string): HTMLElement => document.querySelector(selector) as HTMLElement;

const cssVariable = (name: string): string => getComputedStyle(document.body).getPropertyValue(name).trim();

function readThemeColors(): ThemeColors {
  return {
    graphBackground: cssVariable("--graph-bg"),
    label: cssVariable("--node-label"),
    containsEdge: cssVariable("--contains-edge"),
    importsEdge: cssVariable("--imports-edge"),
    clusterFill: cssVariable("--cluster-fill"),
    clusterRing: cssVariable("--cluster-ring"),
    highlightedEdge: cssVariable("--highlighted-edge"),
    selectedRing: cssVariable("--selected-ring"),
  };
}

/** The stylesheet colours states through these variables, so the colours have one home: STATE_COLORS. */
function defineStateColorVariables(): void {
  for (const state of STATE_ORDER) document.documentElement.style.setProperty(`--state-${state}-color`, STATE_COLORS[state]);
}

/**
 * The one place HTML reaches the DOM. Callers pass HTML built in this file or client-lib.ts, where every string of
 * the document is escaped and markdown went through renderMarkdown; the content security policy is the second layer.
 */
function insertHtml(element: HTMLElement, html: string): void {
  // pi-lens-ignore: ast-grep:no-inner-html, ts-xss-dom-sink
  element.innerHTML = html;
}

function renderMarkdown(markdown: string): string {
  return DOMPurify.sanitize(marked.parse(markdown));
}

function endpoint(end: string | GraphNode): GraphNode | undefined {
  return typeof end === "string" ? renderNodeById.get(end) : end;
}

function endpointId(end: string | GraphNode): string {
  return typeof end === "string" ? end : end.id;
}

// --- Controls, legend and index ----------------------------------------------

function buildControls(): void {
  insertHtml($("#state-toggles"), STATE_ORDER.map(
    (state) =>
      `<button class="toggle" type="button" data-state="${state}" aria-pressed="true">` +
      `<span class="swatch state-${state}"></span>${STATE_LABELS[state]}</button>`,
  ).join(""));
  $("#state-toggles").addEventListener("click", (event) => {
    const toggle = (event.target as Element).closest<HTMLElement>("[data-state]");
    if (!toggle) return;
    const state = toggle.dataset.state as FileState;
    const isNowShown = !filter.states.has(state);
    if (isNowShown) filter.states.add(state);
    else filter.states.delete(state);
    toggle.setAttribute("aria-pressed", String(isNowShown));
    applyFilter();
  });
  const search = $("#search") as HTMLInputElement;
  search.addEventListener("input", () => {
    filter.query = search.value;
    applyFilter();
  });
  const importsToggle = $("#toggle-imports");
  importsToggle.addEventListener("click", () => {
    areImportsShown = !areImportsShown;
    importsToggle.setAttribute("aria-pressed", String(areImportsShown));
    requestRedraw();
  });
}

function buildLegend(): void {
  const states = STATE_ORDER.map((state) => `<div class="item"><span class="swatch state-${state}"></span>${STATE_LABELS[state]}</div>`);
  const kinds = [
    `<div class="item"><span class="shape file"></span>File</div>`,
    `<div class="item"><span class="shape directory"></span>Directory</div>`,
  ];
  const edges = [
    `<div class="item"><span class="edge-line contains"></span>Contains</div>`,
    `<div class="item"><span class="edge-line imports"></span>Imports</div>`,
  ];
  insertHtml($("#legend"), [states, kinds, edges].map((items) => `<div class="legend-row">${items.join("")}</div>`).join(""));
}

/** The index: every node by its path, grouped by state; rebuilt per document, filtered by visibility only. */
function buildIndex(): void {
  const groups = STATE_ORDER.map((state) => {
    const nodes = documentGraph.nodes.filter((node) => node.state === state);
    const rows = nodes.map(
      (node) =>
        `<button class="nav-item" type="button" data-id="${escapeHtml(node.id)}" title="${escapeHtml(node.summary ?? "")}">` +
        `<span class="dot ${node.kind} state-${state}"></span><span class="nm">${pathHtml(node.id)}</span></button>`,
    );
    return (
      `<div class="sb-group" data-group="${state}"><div class="sb-group-head">` +
      `<span class="swatch state-${state}"></span>${STATE_LABELS[state]}<span class="sb-count"></span></div>${rows.join("")}</div>`
    );
  });
  const sidebar = $("#sidebar");
  insertHtml(sidebar, groups.join(""));
  indexRowById = new Map([...sidebar.querySelectorAll<HTMLElement>(".nav-item")].map((row) => [row.dataset.id ?? "", row]));
}

/** A path with its directory part dimmed, so the name stands out in the index. */
function pathHtml(id: string): string {
  if (id.length <= 1) return escapeHtml(id);
  const nameStart = id.lastIndexOf("/", id.endsWith("/") ? id.length - 2 : id.length) + 1;
  if (nameStart === 0) return escapeHtml(id);
  return `<span class="nm-dir">${escapeHtml(id.slice(0, nameStart))}</span><span class="nm-name">${escapeHtml(id.slice(nameStart))}</span>`;
}

/** Show the nodes, edges and index rows that pass the search and the state filter; positions stay. */
function applyFilter(): void {
  const shownCountByState = new Map<FileState, number>(STATE_ORDER.map((state) => [state, 0]));
  for (const node of documentGraph.nodes) {
    const isShown = matchesFilter(node, filter);
    const renderNode = renderNodeById.get(node.id);
    if (renderNode) renderNode.isShown = isShown;
    indexRowById.get(node.id)?.classList.toggle("hidden", !isShown);
    if (isShown) shownCountByState.set(node.state, (shownCountByState.get(node.state) ?? 0) + 1);
  }
  for (const group of $("#sidebar").querySelectorAll<HTMLElement>(".sb-group")) {
    const shownCount = shownCountByState.get(group.dataset.group as FileState) ?? 0;
    group.classList.toggle("hidden", shownCount === 0);
    (group.querySelector(".sb-count") as HTMLElement).textContent = String(shownCount);
  }
  requestRedraw();
}

function markActiveIndexRow(): void {
  $("#sidebar").querySelector(".nav-item.active")?.classList.remove("active");
  if (selectedId === null) return;
  const row = indexRowById.get(selectedId);
  row?.classList.add("active");
  row?.scrollIntoView({ block: "nearest" });
}

// --- Graph canvas -------------------------------------------------------------

function isNodeShown(node: GraphNode): boolean {
  return node.isShown;
}

function isLinkShown(link: GraphLink): boolean {
  if (link.kind === "imports" && !areImportsShown) return false;
  return endpoint(link.source)?.isShown === true && endpoint(link.target)?.isShown === true;
}

function linkColor(link: GraphLink): string {
  if (highlightedLinks.has(link)) return themeColors.highlightedEdge;
  return link.kind === "imports" ? themeColors.importsEdge : themeColors.containsEdge;
}

function linkWidth(link: GraphLink): number {
  return highlightedLinks.has(link) ? LINK_WIDTH.highlighted : LINK_WIDTH[link.kind];
}

/** Re-setting an accessor is how force-graph is asked to redraw once its engine has cooled down. */
function requestRedraw(): void {
  graphInstance?.nodeVisibility(isNodeShown);
}

function initGraph(): void {
  // force-graph empties the element it mounts into, so it gets one of its own beside the legend.
  const container = $("#graph-canvas");
  const graph = ForceGraph()(container)
    .backgroundColor(themeColors.graphBackground)
    .nodeRelSize(NODE_REL_SIZE)
    .nodeVal((node) => (node.radius / NODE_REL_SIZE) ** 2)
    .nodeVisibility(isNodeShown)
    .nodeCanvasObjectMode(() => "replace")
    .nodeCanvasObject(paintNode)
    .nodePointerAreaPaint((node, color, context) => {
      context.fillStyle = color;
      traceNodeShape(node, context, node.radius + POINTER_AREA_PADDING);
      context.fill();
    })
    .linkVisibility(isLinkShown)
    .linkColor(linkColor)
    .linkWidth(linkWidth)
    .linkLineDash((link) => (link.kind === "contains" ? CONTAINS_LINE_DASH : null))
    .linkDirectionalArrowLength((link) => (link.kind === "imports" ? IMPORTS_ARROW_LENGTH : 0))
    .linkDirectionalArrowRelPos(1)
    .onRenderFramePre(paintClusters)
    .onNodeClick((node) => selectNode(node.id))
    .onNodeHover(hoverNode)
    // Once only: the first settled layout decides the view; later layouts never move the camera.
    .onEngineStop(() => {
      if (hasFittedView || documentGraph.nodes.length === 0) return;
      hasFittedView = true;
      graph.zoomToFit(FIT_DURATION_MS, FIT_PADDING_PX);
    });
  graphInstance = graph;

  // Without a fixed size force-graph takes the window's and centres the graph behind the index and the reader.
  const fitSize = (): void => {
    // Restarting the loop repaints at once, so a resize never shows the cleared canvas.
    graph.pauseAnimation().width(container.clientWidth).height(container.clientHeight).resumeAnimation();
  };
  fitSize();
  new ResizeObserver(fitSize).observe(container);
  graph.d3Force("charge").strength((node: GraphNode) => CHARGE.base + CHARGE.perRadius * node.radius);
  const linkForce = graph.d3Force("link");
  linkForce.strength((link: GraphLink) => (link.kind === "contains" ? LINK.containsStrength : LINK.importsStrength));
  linkForce.distance?.((link) => {
    if (link.kind === "imports") return LINK.importsDistance;
    return (endpoint(link.source)?.radius ?? 0) + (endpoint(link.target)?.radius ?? 0) + LINK.containsGap;
  });
  graph.d3Force("cluster", clusterForce());
}

/** Pulls each node towards its directory, so a directory's files and subdirectories settle as one group. */
function clusterForce(): Force {
  let nodes: GraphNode[] = [];
  const force: Force = (alpha) => {
    const pull = CLUSTER_PULL * alpha;
    for (const node of nodes) {
      const parent = node.parent;
      if (parent === null || node.x === undefined || node.y === undefined || parent.x === undefined || parent.y === undefined) continue;
      node.vx = (node.vx ?? 0) + (parent.x - node.x) * pull;
      node.vy = (node.vy ?? 0) + (parent.y - node.y) * pull;
    }
  };
  force.initialize = (initialNodes) => {
    nodes = initialNodes;
  };
  return force;
}

/**
 * A faint disc behind each shown directory but the root, around its shown files: the directory's cluster.
 * Subdirectories are left out, so a parent's disc never swallows its subdirectories' clusters.
 */
function paintClusters(context: CanvasRenderingContext2D, scale: number): void {
  const reach = new Map<GraphNode, number>();
  for (const node of renderNodeById.values()) {
    const parent = node.parent;
    if (node.kind !== "file" || parent === null || parent.parent === null || !node.isShown || !parent.isShown || node.x === undefined || parent.x === undefined) continue;
    const distance = Math.hypot(node.x - parent.x, (node.y ?? 0) - (parent.y ?? 0)) + node.radius + CLUSTER_PADDING;
    if (distance > (reach.get(parent) ?? 0)) reach.set(parent, distance);
  }
  context.fillStyle = themeColors.clusterFill;
  context.strokeStyle = themeColors.clusterRing;
  context.lineWidth = 1 / scale;
  for (const [directory, radius] of reach) {
    context.beginPath();
    context.arc(directory.x ?? 0, directory.y ?? 0, radius, 0, 2 * Math.PI);
    context.fill();
    context.stroke();
  }
}

/** A file is a circle, a directory a square. */
function traceNodeShape(node: GraphNode, context: CanvasRenderingContext2D, radius: number): void {
  const x = node.x ?? 0;
  const y = node.y ?? 0;
  context.beginPath();
  if (node.kind === "directory") context.rect(x - radius, y - radius, 2 * radius, 2 * radius);
  else context.arc(x, y, radius, 0, 2 * Math.PI);
}

function paintNode(node: GraphNode, context: CanvasRenderingContext2D, scale: number): void {
  if (node.x === undefined || node.y === undefined) return;
  const isSelected = node.id === selectedId;
  const isHighlighted = highlightedNodeIds.has(node.id);

  traceNodeShape(node, context, node.radius);
  context.fillStyle = STATE_COLORS[node.state];
  context.fill();
  if (isSelected || isHighlighted) {
    context.lineWidth = (isSelected ? 2.4 : 1.4) / scale;
    context.strokeStyle = themeColors.selectedRing;
    context.stroke();
  }

  const isLabelled = isSelected || isHighlighted || node.id === hoveredId;
  if (isLabelled) paintLabel(node, context, scale, isSelected);
}

function paintLabel(node: GraphNode, context: CanvasRenderingContext2D, scale: number, isSelected: boolean): void {
  const fontSize = Math.max(10 / scale, 3.2);
  const labelY = (node.y ?? 0) + node.radius + 2.5 / scale;
  context.font = `${isSelected ? 500 : 400} ${fontSize}px Outfit, system-ui, -apple-system, "Segoe UI", sans-serif`;
  context.textAlign = "center";
  context.textBaseline = "top";
  context.lineWidth = 3.5 / scale;
  context.strokeStyle = themeColors.graphBackground;
  context.strokeText(node.label, node.x ?? 0, labelY);
  context.fillStyle = themeColors.label;
  context.fillText(node.label, node.x ?? 0, labelY);
}

/** Highlight a node with its edges and direct neighbours; null clears the highlight. */
function highlightNeighbourhood(id: string | null): void {
  highlightedNodeIds.clear();
  highlightedLinks.clear();
  if (id === null) return;
  highlightedNodeIds.add(id);
  for (const link of linksByNodeId.get(id) ?? []) {
    highlightedLinks.add(link);
    highlightedNodeIds.add(endpointId(link.source));
    highlightedNodeIds.add(endpointId(link.target));
  }
}

function hoverNode(node: GraphNode | null): void {
  $("#graph").style.cursor = node ? "pointer" : "";
  hoveredId = node?.id ?? null;
  if (selectedId === null) highlightNeighbourhood(hoveredId);
  requestRedraw();
}

/** Render nodes for the document, reused per id; links and the adjacency built anew. */
function feedGraphData(): void {
  for (const id of renderNodeById.keys()) if (!mapNodeById.has(id)) renderNodeById.delete(id);
  const nodes = documentGraph.nodes.map((node) => {
    const renderNode = renderNodeById.get(node.id) ?? {
      id: node.id,
      kind: node.kind,
      state: node.state,
      label: "",
      radius: 0,
      parent: null,
      isShown: true,
    };
    renderNodeById.set(node.id, renderNode);
    return renderNode;
  });
  updateRenderNodes();
  const links = documentGraph.edges.map((edge): GraphLink => ({ kind: edge.kind, source: edge.source, target: edge.target }));
  linksByNodeId = new Map();
  for (const link of links) {
    for (const id of [endpointId(link.source), endpointId(link.target)]) {
      const nodeLinks = linksByNodeId.get(id) ?? [];
      nodeLinks.push(link);
      linksByNodeId.set(id, nodeLinks);
    }
  }
  graphInstance?.graphData({ nodes, links });
}

/** Copy what may change without a topology change (state, and derived fields) onto the kept render nodes. */
function updateRenderNodes(): void {
  const fileCounts = descendantFileCounts(documentGraph.nodes);
  for (const node of documentGraph.nodes) {
    const renderNode = renderNodeById.get(node.id);
    if (!renderNode) continue;
    renderNode.kind = node.kind;
    renderNode.state = node.state;
    renderNode.label = nodeLabel(node);
    renderNode.radius = nodeRadius(node, fileCounts.get(node.id) ?? 0);
    const parentId = parentIdOf(node);
    renderNode.parent = parentId === null ? null : (renderNodeById.get(parentId) ?? null);
  }
}

// --- Selection and reader -----------------------------------------------------

/** Select a node and open it in the reader; the camera never moves. */
function selectNode(id: string): void {
  if (!mapNodeById.has(id)) return;
  selectedId = id;
  highlightNeighbourhood(id);
  renderReader();
  $("#detail").scrollTop = 0;
  markActiveIndexRow();
  requestRedraw();
}

function renderReader(): void {
  const node = selectedId === null ? undefined : mapNodeById.get(selectedId);
  if (!node) return;
  insertHtml($("#detail"), readerHtml(node, renderMarkdown, (id) => mapNodeById.has(id)));
}

function showEmptyReader(): void {
  insertHtml($("#detail"), `<div class="empty">Select a file or directory to read it, or explore the graph.</div>`);
}

/** Clicks on any `[data-id]` inside the element select that node. */
function selectOnClick(element: HTMLElement): void {
  element.addEventListener("click", (event) => {
    const target = (event.target as Element).closest<HTMLElement>("[data-id]");
    const id = target?.dataset.id;
    if (id !== undefined) selectNode(id);
  });
}

// --- Data source ----------------------------------------------------------------

async function responseText(response: Response): Promise<string> {
  const text = await response.text();
  if (!response.ok) throw new Error(text === "" ? `${response.status} ${response.statusText}` : text);
  return text;
}

async function loadRepositories(): Promise<KnownRepository[]> {
  if (staticDocument !== undefined) return staticDocument.repositories;
  return JSON.parse(await responseText(await fetch("./api/repositories"))) as KnownRepository[];
}

/** The graph's JSON text: equal texts mean an unchanged repository. */
async function loadGraphText(name: string): Promise<string> {
  if (staticDocument === undefined) return responseText(await fetch(`./api/graph?repository=${encodeURIComponent(name)}`));
  const graph = staticDocument.graphs[name];
  if (graph === undefined) throw new Error(`This copy holds no repository named "${name}".`);
  return JSON.stringify(graph);
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

// --- Views ----------------------------------------------------------------------

/** Show the view the fragment names; a view of an older generation stops showing anything. */
function route(): void {
  viewGeneration += 1;
  const repositoryName = repositoryOfFragment(location.hash, staticDocument?.openRepository ?? null);
  if (repositoryName === null) void showStartPage(viewGeneration);
  else void showRepository(repositoryName, viewGeneration);
}

function isCurrentView(generation: number): boolean {
  return generation === viewGeneration;
}

function setView(view: "start" | "graph", heading: string): void {
  document.body.dataset.view = view;
  $("#repository-name").textContent = heading;
  document.title = view === "start" ? "repo-map" : `${heading} · repo-map`;
}

/** The list at once, then each available repository's entry as soon as its own graph arrived. */
async function showStartPage(generation: number): Promise<void> {
  setView("start", "Repositories");
  const startElement = $("#start");
  insertHtml(startElement, `<div class="empty">Loading…</div>`);
  let repositories: KnownRepository[];
  try {
    repositories = await loadRepositories();
  } catch (error) {
    if (isCurrentView(generation)) insertHtml(startElement, `<div class="empty error">${escapeHtml(errorMessage(error))}</div>`);
    return;
  }
  if (!isCurrentView(generation)) return;
  if (repositories.length === 0) {
    insertHtml(startElement, `<div class="empty">No repository is known yet: run repo-map in one.</div>`);
    return;
  }
  const headElement = document.createElement("div");
  headElement.className = "start-head";
  insertHtml(headElement, `<h1>Repositories</h1><span>${repositories.length}</span>`);
  const listElement = document.createElement("ul");
  listElement.className = "repo-list";
  for (const repository of repositories) {
    const itemElement = document.createElement("li");
    itemElement.className = "repo-item";
    insertHtml(itemElement, repositoryEntryHtml(repository, { status: "loading" }));
    listElement.append(itemElement);
    if (repository.isAvailable) void fillStartEntry(repository, itemElement, generation);
  }
  startElement.replaceChildren(headElement, listElement);
}

async function fillStartEntry(repository: KnownRepository, itemElement: HTMLElement, generation: number): Promise<void> {
  let load: GraphLoad;
  try {
    const graph = JSON.parse(await loadGraphText(repository.name)) as MapGraph;
    load = { status: "loaded", summary: summarizeGraph(graph) };
  } catch (error) {
    load = { status: "failed", message: errorMessage(error) };
  }
  if (isCurrentView(generation)) insertHtml(itemElement, repositoryEntryHtml(repository, load));
}

/** Load the repository's graph; served, keep fetching it until the view leaves it. */
async function showRepository(name: string, generation: number): Promise<void> {
  setView("graph", name);
  clearGraphView(name);
  setLiveIndicator(staticDocument === undefined ? "Live" : "Static", staticDocument === undefined);
  let lastText: string | null = null;
  while (isCurrentView(generation)) {
    const fetchStartMs = performance.now();
    try {
      const text = await loadGraphText(name);
      if (!isCurrentView(generation)) return;
      if (text !== lastText) {
        const isReload = lastText !== null;
        showDocument(JSON.parse(text) as MapGraph);
        if (isReload) toast("Map updated");
        lastText = text;
      }
      if (staticDocument === undefined) setLiveIndicator("Live", true);
    } catch (error) {
      if (!isCurrentView(generation)) return;
      if (lastText === null) showError(error);
      if (staticDocument === undefined) setLiveIndicator("Not live", false);
    }
    if (staticDocument !== undefined) return;
    const fetchDurationMs = performance.now() - fetchStartMs;
    await delay(Math.max(MIN_RELOAD_PAUSE_MS, RELOAD_PAUSE_PER_FETCH_DURATION * fetchDurationMs));
  }
}

function delay(durationMs: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, durationMs));
}

/** Forget every node, position, selection and the fitted camera of the repository shown before. */
function clearGraphView(name: string): void {
  documentGraph = { repository: name, nodes: [], edges: [], parseErrorFileCount: 0 };
  showParseErrorNotice(0);
  mapNodeById = new Map();
  renderNodeById.clear();
  linksByNodeId = new Map();
  lastSignature = "";
  hasFittedView = false;
  selectedId = null;
  hoveredId = null;
  highlightNeighbourhood(null);
  graphInstance?.graphData({ nodes: [], links: [] });
  buildIndex();
  applyFilter();
  showEmptyReader();
}

// --- Document ---------------------------------------------------------------------

function showDocument(graph: MapGraph): void {
  documentGraph = graph;
  mapNodeById = new Map(graph.nodes.map((node) => [node.id, node]));
  const fileCount = graph.nodes.filter((node) => node.kind === "file").length;
  const directoryCount = graph.nodes.length - fileCount;
  $("#repository-name").textContent = `${graph.repository} · ${fileCount} files · ${directoryCount} directories`;
  showParseErrorNotice(graph.parseErrorFileCount);

  const signature = topologySignature(graph);
  if (signature !== lastSignature) feedGraphData();
  else updateRenderNodes();
  lastSignature = signature;

  buildIndex();
  applyFilter();
  restoreSelection();
}

/** Keep the selected node selected when it still exists, its reader scrolled where it was. */
function restoreSelection(): void {
  if (selectedId === null || !mapNodeById.has(selectedId)) {
    selectedId = null;
    highlightNeighbourhood(hoveredId !== null && mapNodeById.has(hoveredId) ? hoveredId : null);
    showEmptyReader();
    return;
  }
  const detail = $("#detail");
  const scrollTop = detail.scrollTop;
  highlightNeighbourhood(selectedId);
  renderReader();
  detail.scrollTop = scrollTop;
  markActiveIndexRow();
}

function showError(error: unknown): void {
  insertHtml($("#detail"), `<div class="empty error">${escapeHtml(errorMessage(error))}</div>`);
}

function toast(message: string): void {
  const toastElement = $("#toast");
  toastElement.textContent = message;
  toastElement.classList.add("show");
  setTimeout(() => toastElement.classList.remove("show"), TOAST_DURATION_MS);
}

/** The topbar's pill of files that parsed with errors, beside the live pill; page.ts has no element for it. */
function createParseErrorPill(): void {
  const pill = document.createElement("div");
  pill.id = "parse-errors";
  pill.className = "parse-errors-pill graph-only";
  pill.hidden = true;
  $("#live").before(pill);
}

function showParseErrorNotice(parseErrorFileCount: number): void {
  const notice = parseErrorNotice(parseErrorFileCount);
  const pill = $("#parse-errors");
  pill.hidden = notice === null;
  pill.textContent = notice ?? "";
}

function setLiveIndicator(text: string, isLive: boolean): void {
  $("#live").classList.toggle("stale", !isLive);
  $("#live-text").textContent = text;
}

// --- Theme and graph panel ----------------------------------------------------

/** The stored theme, else the system's preference. */
function applyInitialTheme(): void {
  const stored = localStorage.getItem(THEME_KEY);
  const theme = stored === "light" || stored === "dark" ? stored : matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", theme);
}

function toggleTheme(): void {
  const root = document.documentElement;
  const theme = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", theme);
  localStorage.setItem(THEME_KEY, theme);
  themeColors = readThemeColors();
  graphInstance?.backgroundColor(themeColors.graphBackground);
  requestRedraw();
}

/** The graph column resizes by dragging the splitter or collapses; both persist as layout preferences. */
function initGraphPanelControls(): void {
  const mainElement = $("#main");
  const graphElement = $("#graph");
  const splitter = $("#splitter");
  const toggleButton = $("#toggle-graph");
  const overlay = $("#graph-overlay");
  let lastWidth = localStorage.getItem(GRAPH_WIDTH_KEY) ?? "50%";
  let isCollapsed = localStorage.getItem(GRAPH_COLLAPSED_KEY) === "1";

  function setCollapsed(collapsed: boolean): void {
    isCollapsed = collapsed;
    localStorage.setItem(GRAPH_COLLAPSED_KEY, collapsed ? "1" : "0");
    graphElement.style.width = collapsed ? "0px" : lastWidth;
    splitter.classList.toggle("hidden", collapsed);
    overlay.style.display = collapsed ? "none" : "";
    toggleButton.classList.toggle("active", collapsed);
    toggleButton.title = collapsed ? "Show graph" : "Hide graph";
  }
  setCollapsed(isCollapsed);
  toggleButton.addEventListener("click", () => setCollapsed(!isCollapsed));
  splitter.addEventListener("dblclick", () => setCollapsed(!isCollapsed));

  const MIN_GRAPH_WIDTH_PX = 80;
  const MIN_READER_WIDTH_PX = 260;
  let isDragging = false;
  splitter.addEventListener("mousedown", (event) => {
    if (isCollapsed) return;
    isDragging = true;
    splitter.classList.add("dragging");
    mainElement.classList.add("dragging");
    event.preventDefault();
  });
  window.addEventListener("mousemove", (event) => {
    if (!isDragging) return;
    const mainRect = mainElement.getBoundingClientRect();
    const sidebarWidth = $("#sidebar").getBoundingClientRect().width;
    const maxWidth = Math.max(MIN_GRAPH_WIDTH_PX, mainRect.width - sidebarWidth - MIN_READER_WIDTH_PX);
    const width = Math.max(MIN_GRAPH_WIDTH_PX, Math.min(event.clientX - mainRect.left - sidebarWidth, maxWidth));
    // A percentage resolves against the whole row, sidebar included, so divide by that.
    lastWidth = `${((width / mainRect.width) * 100).toFixed(2)}%`;
    graphElement.style.width = lastWidth;
  });
  window.addEventListener("mouseup", () => {
    if (!isDragging) return;
    isDragging = false;
    splitter.classList.remove("dragging");
    mainElement.classList.remove("dragging");
    localStorage.setItem(GRAPH_WIDTH_KEY, lastWidth);
  });
}

// --- Bootstrap ------------------------------------------------------------------

function start(): void {
  defineStateColorVariables();
  applyInitialTheme();
  themeColors = readThemeColors();
  marked.setOptions({ gfm: true, breaks: false });
  buildControls();
  buildLegend();
  createParseErrorPill();
  selectOnClick($("#sidebar"));
  selectOnClick($("#detail"));
  $("#theme").addEventListener("click", toggleTheme);
  $("#back").addEventListener("click", () => {
    location.hash = "#/";
  });
  initGraphPanelControls();
  initGraph();
  window.addEventListener("hashchange", () => {
    const isInPageAnchor = location.hash.length > 1 && !location.hash.startsWith("#/");
    if (!isInPageAnchor) route();
  });
  route();
}

start();
