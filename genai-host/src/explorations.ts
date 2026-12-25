/**
 * What the app's Findings view reads: the explorations of a repository and the overview of one, both from memory-store's
 * `exploration` plugin, which owns the store and the Markdown.
 * - `GET /explorations?repository=<name>` -> `{explorations: [path]}`, the last changed first
 * - `GET /explorations/overview?path=<path>` -> `{markdown}`
 * - Read only: findings are settled and closed through `memory-store exploration`
 * - Served behind the full token by `server.ts`
 */
import { listExplorations, renderOverview } from "memory-store/exploration";

type Options = { root?: string };

const ROUTES: Record<string, (url: URL, options: Options) => Promise<unknown>> = {
  "/explorations": async (url, options) => ({ explorations: await listExplorations(url.searchParams.get("repository") ?? "", options) }),
  "/explorations/overview": async (url, options) => ({ markdown: await renderOverview(url.searchParams.get("path") ?? "", options) }),
};

const ERROR_STATUS: Record<string, number> = { invalid: 400, invalid_path: 400, not_found: 404 };

/** The answer to an `/explorations` request, `undefined` for any other path. */
export async function handleExplorations(request: Request, url: URL, options: Options = {}): Promise<Response | undefined> {
  const answer = ROUTES[url.pathname];
  if (!answer) return undefined;
  if (request.method !== "GET") return Response.json({ error: "method_not_allowed" }, { status: 405 });
  try {
    return Response.json(await answer(url, options));
  } catch (error) {
    const { code, message } = error as { code?: string; message: string };
    const status = code === undefined ? undefined : ERROR_STATUS[code];
    if (status === undefined) throw error;
    return Response.json({ code, message }, { status });
  }
}
