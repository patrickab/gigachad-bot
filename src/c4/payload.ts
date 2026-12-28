// Turns a parsed workspace into the plain JSON the backend and the diagram editor read.
import type { LayoutedElementView } from '@likec4/core/types'
import { parentOf, nameOf, topLevelOf } from './fqn.ts'
import { edgeKey, pinView, snapshotPath, snapshotText, snapshotView, type SavedLayouts, type Snapshots, type ViewPins } from './layout.ts'
import type { ElementPayload, ModelPayload, TreeEntry, ViewPayload } from './wire.ts'
import type { Workspace } from './workspace.ts'

interface Rendered {
  model: ModelPayload
  /** Every snapshot file the workspace should hold. */
  snapshots: Snapshots
}

// LikeC4 rich text is `{ txt }`, `{ md }` or a bare string.
const markdownText = (value: unknown): string => {
  if (!value || typeof value !== 'object') return typeof value === 'string' ? value : ''
  const record = value as { txt?: string, md?: string }
  return record.txt ?? record.md ?? ''
}

function viewPayload(view: LayoutedElementView, title: string, file: string | null, editable: boolean, pins: ViewPins | undefined): ViewPayload {
  return {
    id: view.id,
    title,
    file,
    scope: view.viewOf ?? null,
    editable,
    manual: pins !== undefined,
    nodes: view.nodes.map((node) => ({
      id: node.id,
      title: node.title,
      kind: node.kind,
      description: markdownText(node.description),
      parent: node.parent ?? null,
      compound: node.children.length > 0,
      x: node.x,
      y: node.y,
      width: node.width,
      height: node.height,
    })),
    edges: view.edges.map((edge) => {
      const id = edgeKey(edge.source, edge.target)
      return { id, source: edge.source, target: edge.target, label: edge.label ?? null, relations: [...edge.relations], bend: pins?.edges[id] ?? null }
    }),
  }
}

function tree(ws: Workspace, views: ViewPayload[]): TreeEntry[] {
  // Views in source order, so "a file's view" is the first it declares.
  const ordered = [...ws.viewIds()].map((id) => ({ id, file: ws.documentPath(ws.viewNode(id)!), scope: views.find((view) => view.id === id)?.scope ?? null }))
  return Object.keys(ws.sources).sort().map((path): TreeEntry => {
    const roots = ws.rootsOf(path)
    const own = ordered.find((view) => view.file === path)?.id ?? null
    const root = roots.length === 1 ? roots[0]! : null
    if (root === null) return { path, role: roots.length === 0 && own ? 'view' : 'file', element: null, view: own }
    const scoped = ordered.find((view) => view.scope === topLevelOf(root))?.id ?? null
    return parentOf(root) === null
      ? { path, role: 'system', element: root, view: own ?? scoped }
      : { path, role: 'module', element: root, view: scoped ?? own }
  })
}

/** The stored layout files to keep. One goes only when its view is gone from a model without errors: an error may hide the view. */
async function keptFiles(ws: Workspace, files: Snapshots): Promise<Snapshots> {
  const model = await ws.model()
  const isKept = (path: string) => {
    const view = snapshotView(path)
    return view !== null && (ws.errors.length > 0 || ws.viewNode(view) !== undefined || model.findView(view) !== null)
  }
  return Object.fromEntries(Object.entries(files).filter(([path]) => isKept(path)))
}

/** Layout files are written anew for every pinned view drawn and kept unchanged for the others. */
export async function renderModel(ws: Workspace, { files, pins, unreadable }: SavedLayouts): Promise<Rendered> {
  const layouted = await ws.layoutedModel()
  const kinds = Object.keys(layouted.specification.elements).sort()
  const elements: ElementPayload[] = [...layouted.elements()].map((element) => {
    const node = ws.elementNode(element.id)
    return {
      id: element.id,
      name: nameOf(element.id),
      kind: element.kind,
      title: element.title,
      description: markdownText(element.$element.description),
      parent: parentOf(element.id),
      file: node ? ws.documentPath(node) : null,
    }
  })
  const views: ViewPayload[] = []
  const snapshots = await keptFiles(ws, files)
  for (const view of layouted.views()) {
    const diagram = view.$view
    if (diagram._type !== 'element') continue
    const pinned = pinView(diagram, pins[view.id])
    const node = ws.viewNode(view.id)
    const title = diagram.title ?? (diagram.viewOf ? layouted.element(diagram.viewOf).title : diagram.id)
    views.push(viewPayload(pinned, title, node ? ws.documentPath(node) : null, ws.isEditable(view.id), pins[view.id]))
    if (pins[view.id]) snapshots[snapshotPath(view.id)] = snapshotText(pinned)
  }
  const unreadableLayouts = unreadable.filter((layout) => layout.file in snapshots)
  return { model: { errors: ws.errors, unreadableLayouts, kinds, elements, views, tree: tree(ws, views) }, snapshots }
}
