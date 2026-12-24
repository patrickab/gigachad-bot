// Model listing and lookup of the Pi adapter, limited to the providers the bridge may serve.
// - Consumes a pi-ai `Models` collection (Pi's `ModelRuntime` in production) and the Vibe plan's model list in Pi's
//   agent dir.
// - Provides `listedModels`, `findServedModel` and `resolveModel` (404 on unknown or unlisted).
// - Listing needs a usable login, lookup does not: an Anthropic model resolves without one.
import { type Api, getSupportedThinkingLevels, type Model, type Models } from "@earendil-works/pi-ai";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { CompletionError, type CompletionModel } from "../contract";

/**
 * Mistral ids on the user's Vibe plan, written by `~/.os/scripts/sync-vibe-models.mjs`.
 * Absent file means no restriction; Pi cannot hide built-in models, so the adapter filters.
 */
function vibePlanModels(): Set<string> | undefined {
  try {
    return new Set<string>(JSON.parse(readFileSync(join(getAgentDir(), "vibe-plan-models.json"), "utf8")));
  } catch {
    return undefined;
  }
}

function isOnPlan(model: Model<Api>): boolean {
  return model.provider !== "mistral" || (vibePlanModels()?.has(model.id) ?? true);
}

/** Anthropic (subscription) plus providers with an API key (`models.json` custom ones like `ollama` too), never Codex. */
async function isListedProvider(models: Models, providerId: string): Promise<boolean> {
  if (providerId === "openai-codex") return false;
  if (providerId === "anthropic") return true;
  return (await models.checkAuth(providerId))?.type === "api_key";
}

/** Look up `<provider>/<model>` (or a bare model id, first match) among the listed providers. */
export async function findServedModel(models: Models, id: string): Promise<Model<Api> | undefined> {
  const slash = id.indexOf("/");
  const model =
    slash > 0
      ? models.getModel(id.slice(0, slash), id.slice(slash + 1))
      : models.getModels().find((candidate) => candidate.id === id);
  if (!model || !isOnPlan(model)) return undefined;
  return (await isListedProvider(models, model.provider)) ? model : undefined;
}

/** The model a request names; `id` comes from an unvalidated body. */
export async function resolveModel(models: Models, id: unknown): Promise<Model<Api>> {
  if (typeof id !== "string" || !id) throw new CompletionError(400, "model is required");
  const model = await findServedModel(models, id);
  if (!model) throw new CompletionError(404, `unknown model ${id}`);
  return model;
}

/** The models with a usable login, each with its Pi thinking ladder. */
export async function listedModels(models: Models): Promise<CompletionModel[]> {
  const available = await models.getAvailable();
  const providers = [...new Set(available.map((model) => model.provider))];
  const listed = new Set(
    (await Promise.all(providers.map(async (id) => ((await isListedProvider(models, id)) ? id : undefined)))).filter(Boolean),
  );
  return available
    .filter((model) => listed.has(model.provider) && isOnPlan(model))
    .map((model) => ({
      id: `${model.provider}/${model.id}`,
      object: "model",
      created: 0,
      owned_by: model.provider,
      name: model.name,
      context_window: model.contextWindow,
      max_tokens: model.maxTokens,
      input: model.input,
      reasoning: model.reasoning,
      thinking_levels: model.reasoning ? getSupportedThinkingLevels(model) : [],
    }));
}
