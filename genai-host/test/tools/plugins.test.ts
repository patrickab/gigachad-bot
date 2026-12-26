// The plugin tools (src/tools/plugins.ts), and which threads are granted them (src/engine/roleDefinition.ts).
import { afterEach, expect, test } from "bun:test";
import { resolve } from "node:path";
import { tmpdir } from "node:os";
import { resolveThreadPlace } from "../../src/engine/roleDefinition";
import { BackendError } from "../../src/tools/backend";
import { PLUGIN_TOOLS, pluginTools } from "../../src/tools/plugins";
import { fakeBackendRequest, fakeToolDeps, startToolServer, type BackendRoutes, type TestToolServer } from "../support/toolServer";

let server: TestToolServer | undefined;
afterEach(() => server?.close());

async function start(routes: BackendRoutes): Promise<TestToolServer> {
  const deps = fakeToolDeps({ requestBackend: fakeBackendRequest(routes), sessionWorkspace: async () => "/git/frog" });
  server = await startToolServer({ tools: pluginTools(deps) });
  return server;
}

test("plugin_list shows every action's signature and a plugin's failure", async () => {
  const actions = [{ name: "runs", signature: "runs(prefix: str = '')", description: "The runs." }];
  const { callTool } = await start({
    "GET /plugins/actions": () => ({
      plugins: [
        { plugin: "lab", title: "Lab", description: "Runs", actions, error: null },
        { plugin: "bad", title: "Bad", description: "", actions: [], error: "server.py does not load" },
      ],
    }),
  });
  const { text } = await callTool("plugin_list", {});
  expect(text).toBe("lab (Lab): Runs\n  runs(prefix: str = ''): The runs.\n\nbad (Bad)\n  error: server.py does not load");
});

test("plugin_call runs in the thread's workspace and passes a refusal on as an error", async () => {
  const calls: unknown[] = [];
  const { callTool } = await start({
    "POST /plugins/call": (call) => {
      calls.push(call);
      if ((call as { action: string }).action === "broken") throw new BackendError(422, "ValueError: no such run");
      return { result: [{ name: "a" }] };
    },
  });
  expect((await callTool("plugin_call", { plugin: "lab", action: "runs", input: { prefix: "a" } })).text).toBe('[{"name":"a"}]');
  expect(calls).toEqual([{ workspace: "/git/frog", plugin: "lab", action: "runs", input: { prefix: "a" } }]);
  const refused = await callTool("plugin_call", { plugin: "lab", action: "broken" });
  expect(refused).toMatchObject({ isError: true, text: "ValueError: no such run" });
});

test("only threads of a project with a plugin get the tools, and a first plugin changes the version", async () => {
  const place = (hasPlugins?: () => Promise<boolean>) =>
    resolveThreadPlace(tmpdir(), "coding", {}, { rolesDirectory: resolve(import.meta.dir, "../../../roles"), globalPlaceFile: null, hasPlugins });
  const [without, withPlugin, unreachable] = [await place(async () => false), await place(async () => true), await place(() => Promise.reject(new Error("down")))];
  const pluginToolsOf = ({ serverTools }: typeof without) => serverTools.gigachad!.filter((tool) => PLUGIN_TOOLS.includes(tool));
  expect(pluginToolsOf(without)).toEqual([]);
  expect(pluginToolsOf(withPlugin)).toEqual([...PLUGIN_TOOLS]);
  expect(withPlugin.version).not.toBe(without.version);
  expect(unreachable).toEqual(without);
});
