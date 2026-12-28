/**
 * Access check of genai-host's HTTP routes, as loopback is no boundary: browser requests are refused, the full token
 * opens every route and the gateway token, the only one for sandboxed processes, just `/v1/*`. The routes answer a
 * wrong method with `methodNotAllowed`.
 */
import { createHash, randomUUID, timingSafeEqual } from "node:crypto";
import { link, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { homedir } from "node:os";

// `||`: an empty XDG_STATE_HOME counts as unset for the backend too, which reads the same token files
export const stateDir = `${process.env.XDG_STATE_HOME || `${homedir()}/.local/state`}/gigachad-bot`;
export const tokenPath = process.env.GENAI_HOST_TOKEN_FILE ?? `${stateDir}/genai-host.token`;
export const gatewayTokenPath = process.env.PI_GATEWAY_TOKEN_FILE ?? `${stateDir}/pi-gateway.token`;

export type Tokens = { full: string; gateway: string };

async function createTokenFile(path: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  const token = Buffer.from(crypto.getRandomValues(new Uint8Array(32))).toString("hex");
  // Linked into place once complete: no reader sees a partial file, and the first of two writers wins
  const draftPath = `${path}.${randomUUID()}`;
  try {
    await writeFile(draftPath, `${token}\n`, { mode: 0o600, flag: "wx" });
    await link(draftPath, path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
  } finally {
    await rm(draftPath, { force: true });
  }
}

/** The token in the file at `path`, which is created with a new one when missing. */
export async function loadToken(path = tokenPath): Promise<string> {
  const content = await readFile(path, "utf8").catch(async (error: NodeJS.ErrnoException) => {
    if (error.code !== "ENOENT") throw error;
    await createTokenFile(path);
    return readFile(path, "utf8");
  });
  const token = content.trim();
  if (!token) throw new Error(`token file ${path} is empty, delete it to create a new token`);
  return token;
}

function digest(value: string): Buffer {
  return createHash("sha256").update(value).digest();
}

function bearerMatches(headerDigest: Buffer, token: string): boolean {
  return timingSafeEqual(headerDigest, digest(`Bearer ${token}`));
}

export function methodNotAllowed(): Response {
  return Response.json({ error: "method_not_allowed" }, { status: 405 });
}

/** The refusal to answer `request` with, or undefined when it may pass. */
export function authorize(request: Request, pathname: string, tokens: Tokens): Response | undefined {
  if (request.headers.get("origin")) return new Response("forbidden", { status: 403 });
  const presented = digest(request.headers.get("authorization") ?? "");
  const full = bearerMatches(presented, tokens.full);
  const gateway = bearerMatches(presented, tokens.gateway) && pathname.startsWith("/v1/");
  if (!full && !gateway) return new Response("unauthorized", { status: 401 });
  return undefined;
}
