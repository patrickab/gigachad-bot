// What applying the diagram editor's edits takes and produces.
import type { Pins, Snapshots } from '../layout.ts'
import type { ModelPayload, Operation, Sources } from '../wire.ts'
import type { TextEdit } from './text.ts'

export type OperationName = Operation['op']

export type Op<K extends OperationName> = Extract<Operation, { op: K }>

export interface ApplyResult {
  sources: Sources
  /** Every snapshot file the workspace should now hold; any other `.likec4/*.snap` is stale. */
  snapshots: Snapshots
  model: ModelPayload
  /**
   * Per operation: the FQN an `addElement` created, the path a `createSystem`,
   * `createModule` or `createView` created, the view id an `addFileView` declared, otherwise null.
   */
  created: Array<string | null>
}

/** A request the current model cannot honour; the message is shown to the user. */
export class OperationError extends Error {}

/** What one operation does: source edits, plus how saved positions change. */
export interface Plan {
  edits: TextEdit[]
  /** Old FQN -> new FQN, for saved positions and the equivalence check. */
  renames?: Record<string, string>
  /** Saved-position changes beyond following `renames`. */
  repin?: (pins: Pins) => Pins
  /** The FQN, file path or view id reported back in `ApplyResult.created`. */
  created?: string
}
