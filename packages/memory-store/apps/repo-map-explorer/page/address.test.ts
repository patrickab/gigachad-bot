// Tests the normalisation of pasted explorer server addresses (contract explorer-app, "Server address").
import { describe, expect, test } from "bun:test";
import { normalizeServerAddress } from "./address.ts";

describe("normalizeServerAddress", () => {
  test.each([
    ["`gigachad-backend.tail8cc40f.ts.net:8448`", "https://gigachad-backend.tail8cc40f.ts.net:8448/"],
    ['"http://127.0.0.1:4321"', "http://127.0.0.1:4321/"],
    ["'https://host.ts.net'", "https://host.ts.net/"],
    ["<https://host.ts.net/>", "https://host.ts.net/"],
    ["  \thost.ts.net \n", "https://host.ts.net/"],
    ["localhost:4321", "https://localhost:4321/"],
    ["https://host.ts.net/map", "https://host.ts.net/map/"],
    ["https://host.ts.net/map/", "https://host.ts.net/map/"],
    ["host.ts.net/a/b", "https://host.ts.net/a/b/"],
    ["https://host.ts.net/map?repo=x", "https://host.ts.net/map/"],
    ["https://host.ts.net/map/#repo/ts/", "https://host.ts.net/map/"],
    ["HTTP://Host.TS.net:80/", "http://host.ts.net/"],
  ])("%p gives %p", (input, expected) => {
    expect(normalizeServerAddress(input)).toBe(expected);
  });

  test.each(["", "   ", "``", "ftp://host.ts.net", "file:///etc/passwd", "https://", "host name.ts.net", "http://:80"])(
    "%p throws",
    (input) => {
      expect(() => normalizeServerAddress(input)).toThrow(Error);
    },
  );
});
