// A local MCP server behind OAuth, with its authorization server on the same port: it registers clients, grants every
// authorization at once, and rotates the refresh token at each renewal, refusing one used twice. `/mcp` answers the
// headers it was sent (or `mcpReply`) to a request with a valid token, and 401 to any other; `/open` answers them always.
export type OAuthMcpServer = {
  url: string;
  openUrl: string;
  /** Lifetime of the tokens granted from now on. */
  tokenLifetimeSeconds: number;
  /** Replaces the token endpoint's answer. */
  tokenReply: (() => Response) | undefined;
  /** Replaces the answer of `/mcp` to a request with a valid token. */
  mcpReply: ((request: Request) => Promise<Response>) | undefined;
  /** False: the authorization server's metadata addresses answer 502. */
  isMetadataPublished: boolean;
  /** Renewals granted so far. */
  renewalCount: number;
  /** Client credentials of the last token request. */
  lastClient: { id: string; secret: string } | undefined;
  /** The server no longer takes the access tokens granted so far. */
  revokeAccessTokens(): void;
  stop(): Promise<void>;
};

export function startOAuthMcpServer(): OAuthMcpServer {
  const accessTokens = new Set<string>();
  const refreshTokens = new Set<string>();
  let grantCount = 0;

  function grantTokens(): Response {
    grantCount += 1;
    const [accessToken, refreshToken] = [`access-${grantCount}`, `refresh-${grantCount}`];
    accessTokens.add(accessToken);
    refreshTokens.add(refreshToken);
    const lifetime = state.tokenLifetimeSeconds;
    return Response.json({ access_token: accessToken, refresh_token: refreshToken, token_type: "Bearer", expires_in: lifetime });
  }

  async function answerTokenRequest(request: Request): Promise<Response> {
    const form = new URLSearchParams(await request.text());
    state.lastClient = clientOf(request, form);
    if (state.tokenReply) return state.tokenReply();
    if (form.get("grant_type") === "authorization_code") return grantTokens();
    const isKnown = refreshTokens.delete(form.get("refresh_token") ?? "");
    if (!isKnown) return Response.json({ error: "invalid_grant" }, { status: 400 });
    state.renewalCount += 1;
    return grantTokens();
  }

  function authorize(query: URLSearchParams): Response {
    const redirectUrl = new URL(query.get("redirect_uri")!);
    redirectUrl.searchParams.set("code", "granted-code");
    redirectUrl.searchParams.set("state", query.get("state")!);
    return Response.redirect(redirectUrl.href, 302);
  }

  const server = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    async fetch(request) {
      const { pathname, searchParams, origin } = new URL(request.url);
      switch (pathname) {
        case "/metadata":
          return Response.json({ resource: `${origin}/mcp`, authorization_servers: [origin] });
        case "/.well-known/oauth-authorization-server":
          if (!state.isMetadataPublished) return new Response("bad gateway", { status: 502 });
          return Response.json({
            issuer: origin,
            authorization_endpoint: `${origin}/authorize`,
            token_endpoint: `${origin}/token`,
            registration_endpoint: `${origin}/register`,
            response_types_supported: ["code"],
            code_challenge_methods_supported: ["S256"],
          });
        case "/register":
          return Response.json({ ...((await request.json()) as object), client_id: "registered-client" }, { status: 201 });
        case "/authorize":
          return authorize(searchParams);
        case "/token":
          return answerTokenRequest(request);
        case "/open":
          return Response.json(Object.fromEntries(request.headers));
        case "/mcp": {
          const token = request.headers.get("authorization")?.replace("Bearer ", "") ?? "";
          if (accessTokens.has(token)) return state.mcpReply?.(request) ?? Response.json(Object.fromEntries(request.headers));
          const challenge = `Bearer resource_metadata="${origin}/metadata"`;
          return new Response("raw refusal", { status: 401, headers: { "www-authenticate": challenge } });
        }
        default:
          return new Response(null, { status: 404 });
      }
    },
  });

  const state: OAuthMcpServer = {
    url: `http://127.0.0.1:${server.port}/mcp`,
    openUrl: `http://127.0.0.1:${server.port}/open`,
    tokenLifetimeSeconds: 3600,
    tokenReply: undefined,
    mcpReply: undefined,
    isMetadataPublished: true,
    renewalCount: 0,
    lastClient: undefined,
    revokeAccessTokens: () => accessTokens.clear(),
    stop: () => server.stop(true),
  };
  return state;
}

function clientOf(request: Request, form: URLSearchParams): { id: string; secret: string } {
  const basic = request.headers.get("authorization")?.replace("Basic ", "");
  if (!basic) return { id: form.get("client_id") ?? "", secret: form.get("client_secret") ?? "" };
  const [id = "", secret = ""] = Buffer.from(basic, "base64").toString().split(":");
  return { id, secret };
}
