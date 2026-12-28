/**
 * The `cheap` tier: small one-shot chores that need no agent, e.g. choosing a folder for a note.
 *
 * - Consumes: `settings.models.cheap` of this checkout's `factory.yaml`, else `models.cheap` of the agent factory's
 *   `defaults.yaml`, both read at every call; the completion bridge
 * - Provides: `askCheapModel`; `cheapModel`, the model it asks; `handleCheapAnswer`, the backend's route to it:
 *   `POST /cheap/answers {request}` -> `{text}`, behind the full token by `server.ts`
 *
 * Invariants:
 * - A pinned preview model (`previewModel.ts`) wins over both files
 * - One question, one answer: no tools, no conversation, given up after `TIMEOUT_MS`
 */
import { join } from "node:path";
import type { Answer } from "../answer-schemas.ts";
import { asRecord, readIfPresent } from "../json.ts";
import { completionBridge } from "./completionBridge.ts";
import { PREVIEW_MODEL } from "./previewModel.ts";

const REPOSITORY = join(import.meta.dirname, "..", "..", "..");
const TIMEOUT_MS = 30_000;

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
  const model = PREVIEW_MODEL ?? (await cheapModel());
  const result = await completionBridge.complete({ model, messages: [{ role: "user", content: request }] }, AbortSignal.timeout(TIMEOUT_MS));
  const text = result.type === "completion" ? result.completion.choices[0]?.message.content : undefined;
  if (!text) throw new Error(`${model} gave no answer`);
  return text;
}

/** The answer to a `/cheap/answers` request, `undefined` for any other path. */
export async function handleCheapAnswer(request: Request, url: URL): Promise<Response | undefined> {
  if (url.pathname !== "/cheap/answers") return undefined;
  if (request.method !== "POST") return Response.json({ error: "method_not_allowed" }, { status: 405 });
  const question = asRecord(await request.json().catch(() => undefined)).request;
  if (typeof question !== "string" || question.trim() === "") return Response.json({ error: "request is missing" }, { status: 400 });
  return Response.json({ text: await askCheapModel(question) } satisfies Answer<"CheapAnswer">);
}

const yamlAt = async (path: string): Promise<Record<string, unknown>> => asRecord(Bun.YAML.parse((await readIfPresent(path)) ?? ""));
