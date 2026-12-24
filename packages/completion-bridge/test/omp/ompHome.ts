// A scratch OMP installation: a config dir with the credential store and a `bin` holding the fake `omp` as the whole PATH.
// `startOmpGateway` adds a gateway already listening on loopback, so the bridge over it starts no process of OMP's services.
import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Completer, Completion } from "../../src/index";
import { createOmpBridge } from "../../src/omp/index";

export const GATEWAY_TOKEN = "gateway-token";

/** What the gateway answers that the fake `omp` serves itself. */
export const OWN_GATEWAY_COMPLETION: Completion = {
  id: "completion-own",
  object: "chat.completion",
  created: 0,
  model: "anthropic/claude",
  choices: [{ index: 0, message: { role: "assistant", content: "from the own gateway" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
};

export type OmpHome = {
  directory: string;
  /** What `createOmpBridge` finds this installation by. */
  environment: Record<string, string>;
  remove(): void;
};

export function createOmpHome(binds: { broker: string; gateway: string }): OmpHome {
  const directory = mkdtempSync(join(tmpdir(), "completion-bridge-omp-"));
  mkdirSync(join(directory, "agent"));
  mkdirSync(join(directory, "bin"));
  writeFileSync(join(directory, "agent", "agent.db"), "");
  writeFileSync(join(directory, "auth-gateway.token"), `${GATEWAY_TOKEN}\n`);
  const executable = join(directory, "bin", "omp");
  writeFileSync(executable, `#!/bin/sh\nexec "${process.execPath}" "${join(import.meta.dir, "fakeOmp.ts")}" "$@"\n`);
  chmodSync(executable, 0o755);
  return {
    directory,
    environment: {
      PATH: join(directory, "bin"),
      PI_CONFIG_DIR: directory,
      GENAI_HOST_OMP_BROKER_BIND: binds.broker,
      GENAI_HOST_OMP_GATEWAY_BIND: binds.gateway,
    },
    remove: () => rmSync(directory, { recursive: true, force: true }),
  };
}

export type RunningOmpGateway = {
  completer: Completer;
  home: OmpHome;
  /** End the gateway and every connection to it. */
  stop(): Promise<void>;
  close(): Promise<void>;
};

/** A bridge over a gateway that answers each completion request with `answer`. */
export function startOmpGateway(answer: (request: Request) => Response | Promise<Response>): RunningOmpGateway {
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    idleTimeout: 0,
    fetch(request) {
      const isCompletion = request.method === "POST" && new URL(request.url).pathname === "/v1/chat/completions";
      if (!isCompletion) return Response.json({ error: `No route: ${request.url}` }, { status: 404 });
      const isAuthorized = request.headers.get("authorization") === `Bearer ${GATEWAY_TOKEN}`;
      return isAuthorized ? answer(request) : Response.json({ error: "unauthorized" }, { status: 401 });
    },
  });
  const bind = `127.0.0.1:${server.port}`;
  // The bridge only asks whether something listens on the broker's address, so the gateway stands in for both.
  const home = createOmpHome({ broker: bind, gateway: bind });
  const completer = createOmpBridge({ environment: home.environment });
  if (!completer) throw new Error("the scratch OMP installation was not found");
  const stop = () => server.stop(true);
  return {
    completer,
    home,
    stop,
    async close() {
      completer.close();
      await stop();
      home.remove();
    },
  };
}
