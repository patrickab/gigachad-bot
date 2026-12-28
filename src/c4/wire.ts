// The shapes the diagram service answers and accepts, as they cross the wire. Types only, and without imports:
// the frontend's type check compiles this file too.

/** `.c4` source text by workspace-relative path. */
export type Sources = Record<string, string>

export interface WorkspaceError {
  message: string
  file: string
  /** Zero-based. */
  line: number
}

export interface ElementPayload {
  id: string
  name: string
  kind: string
  title: string
  description: string
  parent: string | null
  /** The source file declaring it (an `extend` elsewhere does not count). */
  file: string | null
}

export interface NodePayload {
  id: string
  title: string
  kind: string
  description: string
  parent: string | null
  compound: boolean
  x: number
  y: number
  width: number
  height: number
}

export interface EdgePayload {
  /** `source->target`: stable across parses, unlike LikeC4's hashed edge ids. A view edge may merge several relations. */
  id: string
  source: string
  target: string
  label: string | null
  relations: string[]
  /** Saved curve offset, null when the view saves none. */
  bend: number | null
}

export interface ViewPayload {
  id: string
  title: string
  /** The source file declaring the view; null for views LikeC4 generates, like a default `index`. */
  file: string | null
  /** `view x of shop` draws shop's surroundings; a landscape view (null) draws what it names. */
  scope: string | null
  /** Only views made of element includes and excludes map drawing gestures onto the source unambiguously. */
  editable: boolean
  /** Whether readable positions are saved; otherwise LikeC4 lays the view out afresh on every change. */
  manual: boolean
  nodes: NodePayload[]
  edges: EdgePayload[]
}

/**
 * How the UI lists a source file, by what it declares, never by its name.
 * - system: one top-level element
 * - module: one element nested in another file's
 * - view: only views
 * - file: anything else
 */
export interface TreeEntry {
  path: string
  role: 'system' | 'module' | 'view' | 'file'
  /** The system's or module's element. */
  element: string | null
  /** The view a window opens for the file: a module opens its system's. */
  view: string | null
}

/** A saved layout file whose positions cannot be used: its view is laid out automatically and takes none. */
export interface UnreadableLayout {
  view: string
  file: string
  /** Shown to the user. */
  reason: string
}

export interface ModelPayload {
  errors: WorkspaceError[]
  /** Kept apart from `errors`, which refuse a hand edit of the sources. */
  unreadableLayouts: UnreadableLayout[]
  kinds: string[]
  elements: ElementPayload[]
  views: ViewPayload[]
  tree: TreeEntry[]
}

/** A saved node position; a size left out keeps LikeC4's. */
export interface NodePin {
  x: number
  y: number
  width?: number
  height?: number
}

export type Operation =
  /** Creates `<id>/<id>.c4`, one system and its view; `created` holds that path. */
  | { op: 'createSystem', title: string }
  /** Creates a file beside the system's, extending it with one container; `created` holds that path. */
  | { op: 'createModule', system: string, title: string }
  /** Creates a saved view in its own file, `views/<id>.c4`; `created` holds that path. */
  | { op: 'createView', title: string }
  | { op: 'addFileView' }
  | { op: 'addElement', parent: string | null, kind: string, title: string, description?: string, layout?: { view: string } & NodePin }
  | { op: 'addRelation', source: string, target: string, label?: string }
  | { op: 'delete', elements: string[], relations: string[] }
  /** Sent by the backend after a hand edit; `before`: the sources as they were before it. */
  | { op: 'pruneDangling', before: Sources }
  | { op: 'setTitle', element: string, title: string }
  | { op: 'setDescription', element: string, description: string }
  | { op: 'setKind', element: string, kind: string }
  | { op: 'setLabel', relation: string, label: string }
  | { op: 'reparent', element: string, parent: string | null }
  /** With `descendants`, writes `include x, x.**`: the element framing everything inside it. */
  | { op: 'includeInView', view: string, elements: string[], descendants?: boolean }
  /** Edits the view only; the elements stay in the model. */
  | { op: 'removeFromView', view: string, elements: string[] }
  /** Saves positions. A null entry returns a node to LikeC4's placement or straightens a connection. */
  | { op: 'layout', view: string, nodes: Record<string, NodePin | null>, edges: Record<string, { bend: number } | null> }
