/**
 * What the app's Findings view reads: the explorations of a repository and the overview of one, both from memory-store's
 * `exploration` plugin, which owns the store and the Markdown.
 * - `GET /explorations?repository=<name>` -> `{explorations: [path]}`, the last changed first
 * - `GET /explorations/overview?path=<path>` -> `{markdown}`
 * - `session=<id>` on either, repeatable, narrows to the findings these agent sessions or chats recorded or saw again,
 *   and to those whose plan came from such a chat
 * - Read only: findings are settled and closed through `memory-store exploration`
 * - Served behind the full token by `server.ts`
 */
import { listExplorations, renderOverview } from "memory-store/exploration";

type Options = { root?: string };

/** The `session` parameters, undefined without one: no narrowing. */
function sessionsOf(url: URL): string[] | undefined {
  const sessions = url.searchParams.getAll("session");
  return sessions.length === 0 ? undefined : sessions;
}

const ROUTES: Record<string, (url: URL, options: Options) => Promise<unknown>> = {
  "/explorations": async (url, options) => ({ explorations: await listExplorations(url.searchParams.get("repository") ?? "", { ...options, sessions: sessionsOf(url) }) }),
  "/explorations/overview": async (url, options) => ({ markdown: await renderOverview(url.searchParams.get("path") ?? "", { ...options, sessions: sessionsOf(url) }) }),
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
