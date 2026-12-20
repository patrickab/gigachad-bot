// Wire shapes of the Jupyter kernel routes (`/api/jupyter`): the frontend's names for the generated schema types
// (`generated/openapi.ts`), owned by the backend's models. Consumed by the notebook feature (features/notebook).
import type { components } from "@/lib/client/generated/openapi"

type Schemas = components["schemas"]

/** One kernel environment the backend offers for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first. */
export type KernelSpecInfo = Schemas["KernelSpecInfo"]

/** `default`: the spec a notebook opens with when it names none. */
export type KernelSpecs = Schemas["KernelSpecList"]

/** The kernel the backend runs for one notebook path. */
export type RunningKernel = Schemas["KernelRef"]
