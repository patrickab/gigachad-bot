// Types of `/api/architecture`: the LikeC4 workspace read from a project's `.c4` sources and the operations that change them.
import type { ModelPayload, Operation } from "c4/wire"
import type { components } from "@/lib/client/generated/openapi"

export type {
  ElementPayload as ArchitectureElement,
  NodePayload as ArchitectureViewNode,
  TreeEntry as ArchitectureTreeEntry,
  ViewPayload as ArchitectureView,
} from "c4/wire"

type Schemas = components["schemas"]
type Workspace = Schemas["WorkspaceResponse"]

/** `created`: per operation, the element id or new file path it created. */
export type ArchitectureWorkspace = Omit<Workspace, "model" | "created"> & {
  model: Schemas["C4Model"] & ModelPayload
  created: NonNullable<Workspace["created"]>
}

export type ArchitectureOperation = Exclude<Operation, { op: "pruneDangling" }>
