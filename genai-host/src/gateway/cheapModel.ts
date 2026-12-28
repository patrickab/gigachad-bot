/** The model of the `cheap` tier, for one-shot chores that need no agent, and the backend's route to ask it. */
import { join } from "node:path";
import { asRecord, readIfPresent } from "../json.ts";
import { completionBridge } from "./completionBridge.ts";
import { PREVIEW_MODEL } from "./previewModel.ts";

const REPOSITORY = join(import.meta.dirname, "..", "..", "..");
const TIMEOUT_MS = 30_000;

export async function cheapModel(root = REPOSITORY): Promise<string> {
  const { settings } = await yamlAt(join(root, "factory.yaml"));
  const defaults = await yamlAt(join(root, "packages", "agent-factory", "defaults.yaml"));
  const model = asRecord(asRecord(settings).models).cheap ?? asRecord(defaults.models).cheap;
  if (typeof model !== "string") throw new Error("no model is set for the cheap tier");
  return model;
}

export async function askCheapModel(request: string): Promise<string> {
  const model = PREVIEW_MODEL ?? (await cheapModel());
  const result = await completionBridge.complete({ model, messages: [{ role: "user", content: request }] }, AbortSignal.timeout(TIMEOUT_MS));
  const text = result.type === "completion" ? result.completion.choices[0]?.message.content : undefined;
  if (!text) throw new Error(`${model} gave no answer`);
  return text;
}

/** `POST /cheap/answers {request}` -> `{text}`; `undefined` for any other path. */
export async function handleCheapAnswer(request: Request, url: URL): Promise<Response | undefined> {
  if (url.pathname !== "/cheap/answers") return undefined;
  if (request.method !== "POST") return Response.json({ error: "method_not_allowed" }, { status: 405 });
  const question = asRecord(await request.json().catch(() => undefined)).request;
  if (typeof question !== "string" || question.trim() === "") return Response.json({ error: "request is missing" }, { status: 400 });
  return Response.json({ text: await askCheapModel(question) });
}

const yamlAt = async (path: string): Promise<Record<string, unknown>> => asRecord(Bun.YAML.parse((await readIfPresent(path)) ?? ""));
