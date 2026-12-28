/** The model of the `cheap` tier, for one-shot chores that need no agent, and the backend's route to ask it for a contract's answer. */
import { join } from "node:path";
import { type AgentContract, FINDING_TRANSLATION } from "agent-definitions/contracts";
import type { Completer, Completion, CompletionTool } from "completion-bridge";
import type { Answer } from "../answer-schemas.ts";
import { methodNotAllowed } from "../auth.ts";
import { asRecord, readIfPresent } from "../json.ts";
import { completionBridge } from "./completionBridge.ts";
import { PREVIEW_MODEL } from "./previewModel.ts";

const REPOSITORY = join(import.meta.dirname, "..", "..", "..");
const TIMEOUT_MS = 30_000;
/** The contracts the route serves, by name. */
const SERVED_CONTRACTS = new Map<string, AgentContract<unknown>>([[FINDING_TRANSLATION.name, FINDING_TRANSLATION]]);

export async function cheapModel(root = REPOSITORY): Promise<string> {
  const { settings } = await yamlAt(join(root, "factory.yaml"));
  const defaults = await yamlAt(join(root, "packages", "agent-factory", "defaults.yaml"));
  const model = asRecord(asRecord(settings).models).cheap ?? asRecord(defaults.models).cheap;
  if (typeof model !== "string") throw new Error("no model is set for the cheap tier");
  return model;
}

export async function askCheapModel(request: string): Promise<string> {
  const completion = await completeCheaply(request);
  const text = completion.choices[0]?.message.content;
  if (!text) throw new Error(`${completion.model} gave no answer`);
  return text;
}

/** `POST /cheap/answers {request, contract}` -> `CheapAnswer`; `undefined` for any other path. */
export async function handleCheapAnswer(
  request: Request,
  url: URL,
  bridge: Pick<Completer, "complete"> = completionBridge,
): Promise<Response | undefined> {
  if (url.pathname !== "/cheap/answers") return undefined;
  if (request.method !== "POST") return methodNotAllowed();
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
