import { afterEach, expect, test } from "bun:test";
import { BackendError } from "../../src/tools/backend";
import { childSessionTools } from "../../src/tools/childSessions";
import { type BackendRoutes, fakeBackendRequest, fakeToolDeps, startToolServer, TEST_SESSION, type TestToolServer } from "../support/toolServer";

const CHILDREN = `/threads/${TEST_SESSION}/children`;

let server: TestToolServer | undefined;
afterEach(() => server?.close());

async function start(routes: BackendRoutes): Promise<TestToolServer> {
  server = await startToolServer({ tools: childSessionTools(fakeToolDeps({ requestBackend: fakeBackendRequest(routes) })) });
  return server;
}

test("a started child's id is told, and a refusal is the tool's error", async () => {
  const requests: unknown[] = [];
  const { callTool } = await start({
    [`POST ${CHILDREN}`]: (body) => (requests.push(body), "child-1"),
    [`POST ${CHILDREN}/child-2/messages`]: () => {
      throw new BackendError(409, "child-2 is no child session of this one");
    },
  });
  expect((await callTool("start_child_session", { title: "Docs", task: "Write them." })).text).toContain("child-1");
  expect(requests).toMatchObject([{ title: "Docs", task: "Write them." }]);
  expect(await callTool("message_child_session", { id: "child-2", text: "Go on." })).toEqual({ isError: true, text: "child-2 is no child session of this one" });
});
