/**
 * The `cheap` tier: small one-shot chores that need no agent, e.g. choosing a folder for a note.
 *
 * - Consumes: `settings.models.cheap` of this checkout's `factory.yaml`, else `models.cheap` of the agent factory's
 *   `defaults.yaml`, both read at every call; the completion bridge; the contracts of `agent-definitions/contracts`
 * - Provides: `askCheapModel`; `cheapModel`, the model it asks; `handleCheapAnswer`, the backend's route to it:
 *   `POST /cheap/answers {request, contract}` -> `CheapAnswer`, behind the full token by `server.ts`
 *
 * Invariants:
 * - A pinned preview model (`previewModel.ts`) wins over both files
 * - One question, one answer: no conversation, given up after `TIMEOUT_MS`
 * - The route's model gets the contract's tool alone, and its answer is that call's arguments, unchecked
 */
import { join } from "node:path";
import { type AgentContract, FINDING_TRANSLATION } from "agent-definitions/contracts";
import type { Completer, Completion, CompletionTool } from "completion-bridge";
import type { Answer } from "../answer-schemas.ts";
import { asRecord, readIfPresent } from "../json.ts";
import { completionBridge } from "./completionBridge.ts";
import { PREVIEW_MODEL } from "./previewModel.ts";

const REPOSITORY = join(import.meta.dirname, "..", "..", "..");
const TIMEOUT_MS = 30_000;
/** The contracts the route serves, by name. */
const SERVED_CONTRACTS = new Map<string, AgentContract<unknown>>([[FINDING_TRANSLATION.name, FINDING_TRANSLATION]]);

/** The model of the `cheap` tier in the repository at `root`. */
export async function cheapModel(root = REPOSITORY): Promise<string> {
  const { settings } = await yamlAt(join(root, "factory.yaml"));
  const defaults = await yamlAt(join(root, "packages", "agent-factory", "defaults.yaml"));
  const model = asRecord(asRecord(settings).models).cheap ?? asRecord(defaults.models).cheap;
  if (typeof model !== "string") throw new Error("no model is set for the cheap tier");
  return model;
}

/** The cheap model's answer to `request`; rejects when there is none. */
export async function askCheapModel(request: string): Promise<string> {
  const completion = await completeCheaply(request);
  const text = completion.choices[0]?.message.content;
  if (!text) throw new Error(`${completion.model} gave no answer`);
  return text;
}

/** The answer to a `/cheap/answers` request, `undefined` for any other path. */
export async function handleCheapAnswer(
  request: Request,
  url: URL,
  bridge: Pick<Completer, "complete"> = completionBridge,
): Promise<Response | undefined> {
  if (url.pathname !== "/cheap/answers") return undefined;
  if (request.method !== "POST") return Response.json({ error: "method_not_allowed" }, { status: 405 });
  const body = asRecord(await request.json().catch(() => undefined));
  const question = body.request;
  if (typeof question !== "string" || question.trim() === "") return Response.json({ error: "request is missing" }, { status: 400 });
  const contract = SERVED_CONTRACTS.get(String(body.contract));
  if (!contract) return Response.json({ error: "contract is missing or unknown" }, { status: 400 });

  const completion = await completeCheaply(question, [toolOf(contract)], bridge);
  const calls = completion.choices[0]?.message.tool_calls;
  const call = calls?.find((candidate) => candidate.function.name === contract.name);
  if (!call) return Response.json({ error: `${completion.model} did not call ${contract.name}` }, { status: 502 });
  return Response.json({
    text: call.function.arguments,
    model: completion.model,
    usd: completion.usage.cost_usd ?? null,
  } satisfies Answer<"CheapAnswer">);
}

async function completeCheaply(
  request: string,
  tools?: CompletionTool[],
  bridge: Pick<Completer, "complete"> = completionBridge,
): Promise<Completion> {
  const model = PREVIEW_MODEL ?? (await cheapModel());
  const result = await bridge.complete({ model, messages: [{ role: "user", content: request }], tools }, AbortSignal.timeout(TIMEOUT_MS));
  if (result.type !== "completion") throw new Error(`${model} streamed an answer nobody asked to stream`);
  return result.completion;
}

function toolOf({ name, description, schema }: AgentContract<unknown>): CompletionTool {
  return { type: "function", function: { name, description, parameters: schema as Record<string, unknown> } };
}

const yamlAt = async (path: string): Promise<Record<string, unknown>> => asRecord(Bun.YAML.parse((await readIfPresent(path)) ?? ""));
