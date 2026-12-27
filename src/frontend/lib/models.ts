// Model selector helpers: Pi gateway ids, catalog offerings, display names, the pick lists' model groups and reasoning levels.
// - `modelGroups` is what every model picker lists: each draws or flattens these groups, none filters the catalog itself
import type { ModelProvider, ModelsResponse } from "@/lib/domain/types"

export const REASONING_LEVELS = ["none", "low", "medium", "high"] as const

/** Stored selector prefix of Pi gateway models, kept from before Pi: `litellm_proxy/<pi-provider>/<id>`. */
export const PI_LITELLM_ID = "litellm_proxy"
/** `source` of the catalog row holding every Pi gateway pick (backend `pi_models.SOURCE`). */
export const PI_MODEL_SOURCE = "pi"
/** Label of that row, one selector tab listing `<pi-provider>/<model>` (backend `pi_models.PROVIDER_LABEL`). */
export const PI_PROVIDER_LABEL = "Pi"
/** Stored selectors keep their pre-Pi provider ids, the gateway names these providers differently. */
const GATEWAY_PROVIDER_ALIASES: Record<string, string> = { gemini: "google" }

/** The gateway's `<provider>/<id>` of a stored selector, mirror of backend `pi_models.gateway_model_id`: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`. */
export function gatewayModelId(selector: string): string {
  if (selector.startsWith(`${PI_LITELLM_ID}/`)) return selector.slice(PI_LITELLM_ID.length + 1)
  const slash = selector.indexOf("/")
  if (slash === -1) return selector
  const provider = selector.slice(0, slash)
  return `${Object.hasOwn(GATEWAY_PROVIDER_ALIASES, provider) ? GATEWAY_PROVIDER_ALIASES[provider] : provider}${selector.slice(slash)}`
}

/** A provider's models as `provider_id/model` ids. */
export function qualifiedModelIds(provider: ModelProvider): string[] {
  return provider.models.map((model) => `${provider.provider_id}/${model}`)
}

/** The catalog's selector id for the gateway's `<provider>/<id>`, that id itself when no catalog entry names it. */
export function selectorIdOf(models: ModelsResponse, gatewayId: string): string {
  const selectorIds = [...models.providers.flatMap(qualifiedModelIds), ...models.ollama]
  return selectorIds.find((selectorId) => gatewayModelId(selectorId) === gatewayId) ?? gatewayId
}

/** `models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers. */
export function catalogOffering(models: ModelsResponse, gatewayIds: ReadonlySet<string>): ModelsResponse {
  const offered = (selectorId: string) => gatewayIds.has(gatewayModelId(selectorId))
  return {
    ...models,
    ollama: models.ollama.filter(offered),
    providers: models.providers.map((provider) => ({ ...provider, models: provider.models.filter((model) => offered(`${provider.provider_id}/${model}`)) })),
  }
}

export function displayName(m: string): string {
  // Keep the Pi provider segment (`anthropic/claude-opus-5`) so rows stay distinct under the
  // single Pi provider tab. Drop only the stored `litellm_proxy/` prefix.
  if (m.startsWith(`${PI_LITELLM_ID}/`)) return m.slice(PI_LITELLM_ID.length + 1)
  const slash = m.indexOf("/")
  return slash === -1 ? m : m.slice(slash + 1)
}

/** One tab of a model picker, its models as selector ids. */
export interface ModelGroup {
  label: string
  models: string[]
}

const byDisplayName = (a: string, b: string) => displayName(a).localeCompare(displayName(b))

/** Pi picks (`litellm_proxy/<pi-provider>/<id>`) grouped by Pi provider: `Anthropic`, `Mistral`. */
function piProviderGroups(ids: string[]): ModelGroup[] {
  const groups = new Map<string, string[]>()
  for (const id of ids) {
    const name = displayName(id)
    const slash = name.indexOf("/")
    const label = slash === -1 ? PI_PROVIDER_LABEL : name.slice(0, slash)
    groups.set(label, [...(groups.get(label) ?? []), id])
  }
  return [...groups].map(([label, models]) => ({ label: label.charAt(0).toUpperCase() + label.slice(1), models }))
}

/** The served models, one group per provider (Pi's split by Pi provider) in the saved tab order, sorted by display name, without empty groups. */
export function modelGroups(catalog: ModelsResponse): ModelGroup[] {
  const unavailable = new Set(catalog.unavailable)
  const providerGroups = catalog.providers.flatMap((provider) => provider.source === PI_MODEL_SOURCE
    ? piProviderGroups(qualifiedModelIds(provider))
    : [{ label: provider.label, models: qualifiedModelIds(provider) }])
  const servedGroups = [{ label: "Ollama", models: catalog.ollama }, ...providerGroups]
    .map(({ label, models }) => ({ label, models: models.filter((model) => !unavailable.has(model)).sort(byDisplayName) }))
    .filter((group) => group.models.length > 0)
  return orderProviders(servedGroups, catalog.tab_order)
}

/** `providers` in the saved tab order. Unlisted providers (never dragged, or new
 *  since the order was saved) fall to the end, alphabetical, the same rank rule
 *  PromptStore uses for prompt display order. */
function orderProviders<T extends { label: string }>(providers: T[], tabOrder: string[]): T[] {
  return [...providers].sort((a, b) => {
    const ai = tabOrder.indexOf(a.label)
    const bi = tabOrder.indexOf(b.label)
    if (ai !== -1 && bi !== -1) return ai - bi
    if (ai !== -1) return -1
    if (bi !== -1) return 1
    return a.label.localeCompare(b.label)
  })
}

/** `model` while the catalog loads (undefined or null) or when it serves it, else null: a remembered model may be gone. */
export function servedModel(catalog: ModelsResponse | null | undefined, model: string | null): string | null {
  if (!catalog || !model) return model
  const gatewayId = gatewayModelId(model)
  return modelGroups(catalog).some((group) => group.models.some((served) => gatewayModelId(served) === gatewayId)) ? model : null
}
