// Calls to the findings routes: read, dismiss and reopen what agents found in a repository. `repo` is a folder of that repository.
import type { components } from "../generated/openapi"
import { apiClient, relayedDataOf } from "../http/request"

type Schemas = components["schemas"]
export type FindingsPanel = Schemas["FindingsPanel"]
export type FindingSection = Schemas["FindingSection"]
export type FindingRef = Schemas["FindingRef"]
export type FindingHead = Schemas["FindingHead"]
export type FindingDetails = Schemas["FindingDetails"]
export type Explanation = Schemas["Explanation"]
export type ExplanationState = FindingHead["explanationState"]
export type Level = NonNullable<FindingHead["gain"]>
/** A collapsed section, filled only when asked for. */
export type PanelSection = "medium" | "closedByExplainer"

/** With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill. */
export async function readFindingsPanel(
  repo: string,
  request: { sessions?: readonly string[]; exploration?: string; open?: readonly PanelSection[] },
): Promise<FindingsPanel> {
  const { sessions = [], exploration, open = [] } = request
  const query = { repo, session: [...sessions], exploration, open: [...open] }
  return relayedDataOf(apiClient.GET("/api/pi/findings/panel", { params: { query } }))
}

/** The details of `findings` in the order asked. */
export async function readFindingDetails(repo: string, findings: readonly FindingRef[]): Promise<FindingDetails[]> {
  const body = { repo, findings: [...findings] }
  const answer = await relayedDataOf(apiClient.POST("/api/pi/findings/details", { body }))
  return answer.findings
}

export async function dismissFindings(repo: string, findings: readonly FindingRef[], reason: string): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/findings/dismiss", { body: { repo, findings: [...findings], reason } }))
}

export async function reopenFindings(repo: string, findings: readonly FindingRef[]): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/findings/reopen", { body: { repo, findings: [...findings] } }))
}

export async function startFindingsCleanUp(repo: string): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/findings/clean-up", { body: { repo } }))
}
