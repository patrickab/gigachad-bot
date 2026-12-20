/**
 * Completion gateway and quota: `GET /v1/models`, `POST /v1/chat/completions`, `GET /usage` (.docs/pi-migration.md "Gateway").
 *
 * - Consumes: Pi's `ModelRuntime` (created once, lazily, reloading `models.json`, see `runtime.ts` for what it may write),
 *   optionally the OMP gateway (`omp.ts`), which takes the Anthropic chat completions; the preview model pin
 *   (`previewModel.ts`, contract preview-model-pin): while set, every chat completion runs on it whatever model the
 *   request names, and the response names the pinned model
 * - Provides: `handleGateway(request, url)` for `server.ts` (undefined for other routes), `createGateway` for tests
 */
import type { Models } from "@earendil-works/pi-ai";
import { chatCompletions } from "./completions.ts";
import { modelsBody } from "./models.ts";
import { type OmpGateway, ompGateway } from "./omp.ts";
import { errorResponse, HttpError, type OpenAIRequest } from "./openai.ts";
import { PREVIEW_MODEL } from "./previewModel.ts";
import { reloadingPiRuntime } from "./runtime.ts";
import { createUsage, type FetchJson } from "./usage.ts";

export type GatewayHandler = (request: Request, url: URL) => Promise<Response | undefined>;

/**
 * The gateway routes over `models`, resolved on first use; `omp` takes the chat completions it handles; `pinnedModel`
 * replaces the model of every chat completion.
 */
export function createGateway(
  models: () => Promise<Models>,
  fetchJson?: FetchJson,
  omp?: OmpGateway,
  pinnedModel?: string,
): GatewayHandler {
  const usage = createUsage(models, fetchJson);
  return async (request, url) => {
    const route = `${request.method} ${url.pathname}`;
    try {
      if (route === "GET /v1/models") return Response.json(await modelsBody(await models()));
      if (route === "POST /v1/chat/completions") {
        let text = await request.text();
        let body: OpenAIRequest;
        try {
          body = JSON.parse(text);
        } catch {
          throw new HttpError(400, "request body is not JSON");
        }
        if (pinnedModel !== undefined) {
          body = { ...body, model: pinnedModel };
          text = JSON.stringify(body);
        }
        if (omp?.handles(body?.model)) return await omp.forward(request, text);
        return await chatCompletions(await models(), body, request.signal);
      }
      if (route === "GET /usage") return await usage(url.searchParams.get("refresh") === "1");
      return undefined;
    } catch (error) {
      return errorResponse(error);
    }
  };
}

/** Completion gateway (/v1/models, /v1/chat/completions) and /usage over Pi's runtime, Anthropic completions through OMP when installed. */
export const handleGateway: GatewayHandler = createGateway(reloadingPiRuntime(), undefined, ompGateway(), PREVIEW_MODEL);
