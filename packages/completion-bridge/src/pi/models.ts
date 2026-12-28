// The models the bridge serves: never Codex's, and of Mistral's only those on the Vibe plan where a list of them exists.
// Listing needs a usable login, lookup does not: an Anthropic model resolves without one.
import { type Api, getSupportedThinkingLevels, type Model, type Models } from "@earendil-works/pi-ai";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { CompletionError, type CompletionModel } from "../contract";

/** Whether a Mistral id is on the Vibe plan: any id without a list, none with an unreadable or damaged one. */
function readVibePlan(): (modelId: string) => boolean {
  const path = join(getAgentDir(), "vibe-plan-models.json");
  try {
    const ids: unknown = JSON.parse(readFileSync(path, "utf8"));
    const isIdList = Array.isArray(ids) && ids.every((id) => typeof id === "string");
    if (!isIdList) throw new Error("not a list of model ids");
    const plan = new Set(ids);
    return (modelId) => plan.has(modelId);
  } catch (error) {
    const { code } = error as NodeJS.ErrnoException;
    if (code === "ENOENT") return () => true;
    // Without the error's text, which can quote the file
    const reason = code ? `unreadable (${code})` : "damaged";
    console.warn(`completion-bridge: no Mistral model is served, ${path} is ${reason}`);
    return () => false;
  }
}

/** A filter for the models the Vibe plan allows, which reads the plan's list at most once. */
function vibePlanFilter(): (model: Model<Api>) => boolean {
  let isOnPlan: ((modelId: string) => boolean) | undefined;
  return (model) => model.provider !== "mistral" || (isOnPlan ??= readVibePlan())(model.id);
}

/** Anthropic's subscription and every provider with an API key, never Codex. */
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
  if (!model || !vibePlanFilter()(model)) return undefined;
  return (await isListedProvider(models, model.provider)) ? model : undefined;
}

/** The model a request names; `id` comes from an unvalidated body. */
export async function resolveModel(models: Models, id: unknown): Promise<Model<Api>> {
  if (typeof id !== "string" || !id) throw new CompletionError(400, "model is required");
  const model = await findServedModel(models, id);
  if (!model) throw new CompletionError(404, `unknown model ${id}`);
  return model;
}

/** The models with a usable login. */
export async function listedModels(models: Models): Promise<CompletionModel[]> {
  const available = await models.getAvailable();
  const providers = [...new Set(available.map((model) => model.provider))];
  const listed = new Set(
    (await Promise.all(providers.map(async (id) => ((await isListedProvider(models, id)) ? id : undefined)))).filter(Boolean),
  );
  const isOnPlan = vibePlanFilter();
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
