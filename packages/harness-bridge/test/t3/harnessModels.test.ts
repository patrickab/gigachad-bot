// harnesses() keeps every harness's model list current: the fork rebuilds a provider's models only on a full check,
// and a provider with usage windows (Claude) never gets one on its interval, so listing asks for a model catalog
// refresh as T3's own model picker does. The fork's wire is faked: no real server can publish a new manifest on cue.
import { expect, test } from "bun:test";

import { T3Engine } from "../../src/t3/engine";
import type { Wire } from "../../src/t3/wire";

/** A wire answering `server.getConfig` with no providers and `server.refreshProviders` with `refresh`. */
function fakeWire(refresh: () => Promise<unknown>): Wire & { calls: [string, unknown][] } {
  const calls: [string, unknown][] = [];
  return {
    calls,
    isClosed: false,
    async call<Result>(tag: string, payload: unknown): Promise<Result> {
      calls.push([tag, payload]);
      if (tag === "server.refreshProviders") return (await refresh()) as Result;
      if (tag === "server.getConfig") return { providers: [] } as Result;
      throw new Error(`unexpected call ${tag}`);
    },
    stream: () => {
      throw new Error("unexpected stream");
    },
    http: () => {
      throw new Error("unexpected http");
    },
    close: () => {},
  };
}

test("listing harnesses asks the engine to refresh its model catalog", async () => {
  const wire = fakeWire(async () => ({ providers: [] }));

  await new T3Engine(wire).harnesses();

  expect(wire.calls).toContainEqual(["server.refreshProviders", { modelCatalogOnly: true }]);
});

test("a failed model catalog refresh still lists the harnesses", async () => {
  const wire = fakeWire(() => Promise.reject(new Error("manifest fetch failed")));

  expect(await new T3Engine(wire).harnesses()).toEqual([]);
});
