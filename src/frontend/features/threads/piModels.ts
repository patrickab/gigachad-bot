// Translates between the names of one model: the harness's, Pi's `provider` and `id`, and the catalog's selectors.
import type { Harness, Model } from "@/lib/domain/threads"
import { gatewayModelId } from "@/lib/models"

export interface PiModel { id: string; name?: string; provider: string }

/** Splits Pi's `<provider>/<id>` slug at its first slash; a model without one belongs to the harness. */
export function piModelOf(harness: Harness, model: Model): PiModel {
  const slash = model.id.indexOf("/")
  if (slash <= 0) return { provider: harness.id, id: model.id, name: model.label }
  return { provider: model.id.slice(0, slash), id: model.id.slice(slash + 1), name: model.label }
}

/**
 * The gateway's `<provider>/<id>` of a Pi model.
 * The `id` of a model of provider `gateway` is that already: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.
 */
export function piGatewayId(model: PiModel): string {
  return model.provider === "gateway" ? model.id : `${model.provider}/${model.id}`
}

/** The model a catalog selector names, preferring the session's own provider to `gateway`. */
export function piModelFor(models: PiModel[], selector: string): PiModel | null {
  const gatewayId = gatewayModelId(selector)
  const matches = models.filter((model) => piGatewayId(model) === gatewayId)
  return matches.find((model) => model.provider !== "gateway") ?? matches[0] ?? null
}
