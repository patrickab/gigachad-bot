// How a harness model, Pi's own model naming and the catalog's selectors name the same model. No UI: the phone uses it too.
import type { Harness, Model } from "@/lib/domain/threads"
import { gatewayModelId } from "@/lib/models"
import type { PiModel } from "./types"

/** A harness model as the Pi model controls name it: Pi's slug `<provider>/<id>` split at its first slash. */
export function piModelOf(harness: Harness, model: Model): PiModel {
  const slash = model.id.indexOf("/")
  if (slash <= 0) return { provider: harness.id, id: model.id, name: model.label }
  return { provider: model.id.slice(0, slash), id: model.id.slice(slash + 1), name: model.label }
}

/**
 * The gateway's `<provider>/<id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's provider `gateway`
 * (genai-host's gateway, for providers the session has no key for) is already named so: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.
 */
export function piGatewayId(model: PiModel): string {
  return model.provider === "gateway" ? model.id : `${model.provider}/${model.id}`
}

/** The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session offers none. */
export function piModelFor(models: PiModel[], selector: string): PiModel | null {
  const gatewayId = gatewayModelId(selector)
  const matches = models.filter((model) => piGatewayId(model) === gatewayId)
  return matches.find((model) => model.provider !== "gateway") ?? matches[0] ?? null
}
