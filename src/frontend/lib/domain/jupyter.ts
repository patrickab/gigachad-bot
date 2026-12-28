// Types of the Jupyter kernel routes (`/api/jupyter`).
import type { components } from "@/lib/client/generated/openapi"

type Schemas = components["schemas"]

/** A kernel environment offered for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first. */
export type KernelSpecInfo = Schemas["KernelSpecInfo"]

/** `default`: the spec a notebook opens with when it names none. */
export type KernelSpecs = Schemas["KernelSpecList"]

/** The kernel running for one notebook path. */
export type RunningKernel = Schemas["KernelRef"]
