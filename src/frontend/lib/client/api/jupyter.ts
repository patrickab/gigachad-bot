// Jupyter notebook kernel routes (`backend/routes/jupyter.py`), typed by the backend's schema through `apiClient`.
import { apiClient, dataOf } from "../http/request"
import type { KernelSpecs, RunningKernel } from "@/lib/domain/jupyter"

/** The kernel environments for the notebook at absolute `path`, and the one it opens with. */
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs> {
  return dataOf(apiClient.GET("/api/jupyter/kernelspecs", { params: { query: { path } }, signal }))
}

/** Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. */
export function startKernel(path: string, name: string): Promise<RunningKernel> {
  return dataOf(apiClient.POST("/api/jupyter/kernel", { body: { path, name } }))
}

/** Shut the kernel of the notebook at `path` down, whether or not one runs. */
export function shutdownKernel(path: string): Promise<void> {
  return dataOf(apiClient.DELETE("/api/jupyter/kernel", { params: { query: { path } } }))
}
