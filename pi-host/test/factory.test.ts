/** Factory routes against stand-in `factory` CLIs named through `AGENT_FACTORY_CLI` (never the installed package). */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { chmod, mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { handleFactory } from "../src/factory.ts";
import { findSession } from "../src/host/local/sessions.ts";

let scratch: string;
let scripts = 0;
const savedCli = process.env.AGENT_FACTORY_CLI;

/** Write a stand-in CLI running `body` (a shell script), name it in `AGENT_FACTORY_CLI` and return its path. */
async function useCli(body: string): Promise<string> {
  scripts += 1;
  const cli = join(scratch, `factory-${scripts}`);
  await writeFile(cli, `#!/bin/sh\n${body}\n`);
  await chmod(cli, 0o755);
  process.env.AGENT_FACTORY_CLI = cli;
  return cli;
}

beforeAll(async () => {
  scratch = await mkdtemp(join(tmpdir(), "pi-host-factory-"));
});

afterAll(async () => {
  if (savedCli === undefined) delete process.env.AGENT_FACTORY_CLI;
  else process.env.AGENT_FACTORY_CLI = savedCli;
  await rm(scratch, { recursive: true, force: true });
});

/** Call the factory router and return status and JSON body. */
async function call(method: string, path: string, body?: string): Promise<{ status: number; json: Record<string, unknown> }> {
  const url = new URL(`http://pi-host${path}`);
  const response = await handleFactory(new Request(url, { method, ...(body === undefined ? {} : { body }) }), url);
  if (!response) throw new Error(`factory did not handle ${method} ${path}`);
  return { status: response.status, json: (await response.json()) as Record<string, unknown> };
}

function callAction(action: string, params?: unknown): Promise<{ status: number; json: Record<string, unknown> }> {
  return call("POST", "/factory/call", JSON.stringify({ action, params }));
}

describe("factory routes", () => {
  test("a call passes action and params to the CLI on stdin and answers its stdout JSON", async () => {
    const received = join(scratch, "received");
    await useCli(`printf '%s\\n' "$@" > "${received}"; cat >> "${received}"; echo '{"repos": ["/git/repo"]}'`);

    expect(await callAction("repos.list", { repo: "/x" })).toEqual({ status: 200, json: { result: { repos: ["/git/repo"] } } });
    expect(await Bun.file(received).text()).toBe('repos.list\n-\n--json\n{"repo":"/x"}');

    await callAction("repos.list");
    expect(await Bun.file(received).text()).toBe("repos.list\n-\n--json\n{}");
  });

  test("an origin runs the CLI with it as PI_SESSION_ID, none leaves the variable unset, a non-string one is 400", async () => {
    const savedSession = process.env.PI_SESSION_ID;
    delete process.env.PI_SESSION_ID;
    try {
      await useCli(`printf '"%s"' "\${PI_SESSION_ID-unset}"`);
      const withOrigin = JSON.stringify({ action: "brainstorm.open", params: { repo: "/x" }, origin: "session-1" });
      expect(await call("POST", "/factory/call", withOrigin)).toEqual({ status: 200, json: { result: "session-1" } });
      expect(await callAction("brainstorm.open", { repo: "/x" })).toEqual({ status: 200, json: { result: "unset" } });
      for (const origin of [42, "", null]) {
        const body = JSON.stringify({ action: "brainstorm.open", params: {}, origin });
        expect(await call("POST", "/factory/call", body)).toMatchObject({ status: 400, json: { error: "invalid" } });
      }
    } finally {
      if (savedSession !== undefined) process.env.PI_SESSION_ID = savedSession;
    }
  });

  test("an empty or `undefined` stdout answers null", async () => {
    for (const stdout of ["", "undefined"]) {
      await useCli(`echo "${stdout}"`);
      expect(await callAction("tasks.remove")).toEqual({ status: 200, json: { result: null } });
    }
  });

  test("/factory/actions answers the catalogue of `factory actions --json`", async () => {
    await useCli(`[ "$1 $2" = "actions --json" ] || exit 9; echo '{"repos.list": {"mutates": false}}'`);
    expect(await call("GET", "/factory/actions")).toEqual({ status: 200, json: { actions: { "repos.list": { mutates: false } } } });
  });

  test("a CLI swapped between two requests is seen by the second", async () => {
    await useCli(`echo '"old release"'`);
    expect((await callAction("version")).json.result).toBe("old release");
    await useCli(`echo '"new release"'`);
    expect((await callAction("version")).json.result).toBe("new release");
  });

  test("a refusal on stdout answers its code's status with code, message and detail", async () => {
    const statuses = { invalid: 400, not_found: 404, busy: 409, refused: 409, failed: 500 };
    for (const [code, status] of Object.entries(statuses)) {
      const document = JSON.stringify({ error: { code, message: "it went wrong", detail: { force: true } } });
      await useCli(`echo '${document}'; echo "factory: ${code}: it went wrong" >&2; exit 1`);
      expect(await callAction("tasks.remove")).toEqual({ status, json: { error: code, message: "it went wrong", detail: { force: true } } });
    }
  });

  test("a refusal only on stderr answers code and message from its line", async () => {
    await useCli(`echo "some warning" >&2; echo "factory: refused: task 6f1c has unmerged work" >&2; exit 1`);
    expect(await callAction("tasks.remove")).toEqual({ status: 409, json: { error: "refused", message: "task 6f1c has unmerged work" } });
  });

  test("a missing or non-executable CLI is 503 factory_plugin_missing naming the source", async () => {
    const notExecutable = join(scratch, "not-executable");
    await writeFile(notExecutable, "#!/bin/sh\necho '{}'\n");
    for (const cli of [join(scratch, "absent"), notExecutable]) {
      process.env.AGENT_FACTORY_CLI = cli;
      for (const answer of [await call("GET", "/factory/actions"), await callAction("repos.list")]) {
        expect(answer.status).toBe(503);
        expect(answer.json.error).toBe("factory_plugin_missing");
        expect(answer.json.message).toContain("https://github.com/patrickab/agent-factory");
        expect(answer.json.message).toContain(cli);
      }
    }
  });

  test("a crash or unparseable output is 500 failed with the exit code and stderr's last line", async () => {
    const runs: Record<string, string[]> = {
      'echo "first" >&2; echo "disk full" >&2; exit 3': ["exited with 3", "disk full"],
      'echo "not json"; echo "last words" >&2': ["exited with 0", "last words"],
      'echo "factory: refused: half" >&2; kill -9 $$': ["SIGKILL", "factory: refused: half"],
    };
    for (const [body, parts] of Object.entries(runs)) {
      await useCli(body);
      const answer = await callAction("repos.list");
      expect(answer.status).toBe(500);
      expect(answer.json.error).toBe("failed");
      for (const part of parts) expect(answer.json.message).toContain(part);
    }
  });

  test("a bad body is 400 invalid, a wrong method is 405, other paths are not the factory's", async () => {
    expect(await call("POST", "/factory/call", "not json")).toMatchObject({ status: 400, json: { error: "invalid" } });
    expect(await call("POST", "/factory/call", JSON.stringify({ params: {} }))).toMatchObject({ status: 400, json: { error: "invalid" } });
    expect((await call("GET", "/factory/call")).status).toBe(405);
    expect((await call("POST", "/factory/actions")).status).toBe(405);
    for (const path of ["/factory/restart", "/factory/draft"]) {
      const url = new URL(`http://pi-host${path}`);
      expect(await handleFactory(new Request(url, { method: "POST" }), url)).toBeUndefined();
    }
  });
});

describe("findSession", () => {
  test("finds a wave agent's session two levels below the waves root", async () => {
    const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
    const sessionId = "0dec5663-4bf3-475a-91a6-40f5bf4b64d7";
    const agentDir = join(scratch, "agent");
    const sessionDir = join(agentDir, "factory", "waves", "77d449a3", "sessions");
    await mkdir(sessionDir, { recursive: true });
    const sessionPath = join(sessionDir, `2026-12-13T23-38-50-835Z_${sessionId}.jsonl`);
    await writeFile(sessionPath, `${JSON.stringify({ type: "session", version: 3, id: sessionId, timestamp: "2026-12-13T23:38:50.835Z", cwd: "/tmp" })}\n`);
    process.env.PI_CODING_AGENT_DIR = agentDir;
    try {
      expect(await findSession(sessionId)).toBe(sessionPath);
    } finally {
      if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
      else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
    }
  });

  test("finds a plan wave agent's session through the wave's symlink into the memory store", async () => {
    const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
    const sessionId = "4b16f373-0560-4c65-862e-f3d8efcd7727";
    const agentDir = join(scratch, "agent-linked");
    const runDir = join(scratch, "memory_store", "repo", "plan", "run", "waves", "plan", "specification-1", "cef2a62f");
    await mkdir(join(runDir, "sessions"), { recursive: true });
    await mkdir(join(agentDir, "factory", "waves"), { recursive: true });
    await symlink(runDir, join(agentDir, "factory", "waves", "cef2a62f-eac1-426a-af49-e8c861ec5746"));
    const linkedPath = join(agentDir, "factory", "waves", "cef2a62f-eac1-426a-af49-e8c861ec5746", "sessions", `2026-12-19T21-49-24-837Z_${sessionId}.jsonl`);
    await writeFile(linkedPath, `${JSON.stringify({ type: "session", version: 3, id: sessionId, timestamp: "2026-12-19T21:49:24.837Z", cwd: "/tmp" })}\n`);
    process.env.PI_CODING_AGENT_DIR = agentDir;
    try {
      expect(await findSession(sessionId)).toBe(linkedPath);
    } finally {
      if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
      else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
    }
  });
});
