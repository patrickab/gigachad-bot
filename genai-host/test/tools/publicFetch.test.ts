// The guard of the chats' page fetches: which addresses count as public, checked on every hop, and the pinned connection
import { afterEach, expect, test } from "bun:test";
import { networkInterfaces } from "node:os";
import { fetchPublic, isPublicAddress } from "../../src/tools/publicFetch";

const realFetch = globalThis.fetch;
const PUBLIC_ADDRESS = "93.184.215.14";
const signal = new AbortController().signal;

afterEach(() => {
  globalThis.fetch = realFetch;
});

type Sent = { url: string; init: BunFetchRequestInit };

/** Answers every request with the next of `responses`; returns what was sent. */
function stubFetch(...responses: Response[]): Sent[] {
  const sent: Sent[] = [];
  globalThis.fetch = Object.assign(async (input: RequestInfo | URL, init?: RequestInit) => {
    sent.push({ url: String(input), init: init as BunFetchRequestInit });
    return responses.shift()!;
  }, { preconnect: realFetch.preconnect });
  return sent;
}

test.each([
  "127.0.0.1", "127.8.8.8", "0.0.0.0", "10.1.2.3", "172.31.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "100.127.255.254",
  "224.0.0.1", "255.255.255.255", "::", "::1", "::ffff:127.0.0.1", "::ffff:8.8.8.8", "fe80::1", "fc00::1", "fd7a:115c:a1e0::1",
  "64:ff9b::7f00:1", "2002:7f00:1::1", "2001::1", "ff02::1", "not-an-address",
])("%s is not public", (address) => {
  expect(isPublicAddress(address)).toBe(false);
});

test.each([PUBLIC_ADDRESS, "100.63.255.255", "100.128.0.1", "172.32.0.1", "2606:4700:4700::1111"])("%s is public", (address) => {
  expect(isPublicAddress(address)).toBe(true);
});

test("no address of this host is public", () => {
  const own = Object.values(networkInterfaces()).flatMap((entries) => entries ?? []).map(({ address }) => address);
  expect(own.filter(isPublicAddress)).toEqual([]);
});

test.each([
  "http://127.0.0.1/", "http://2130706433/", "http://0x7f.1/", "http://localhost/", "http://[::1]/", "http://[::ffff:127.0.0.1]/", "file:///etc/passwd",
])("%s is refused before anything is sent", async (url) => {
  const sent = stubFetch();
  await expect(fetchPublic(new URL(url), {}, signal)).rejects.toThrow(/not a public address|Not an http/);
  expect(sent).toEqual([]);
});

test("a name with one address that is not public is refused", async () => {
  const sent = stubFetch();
  const fetched = fetchPublic(new URL("https://mixed.test/"), {}, signal, async () => [PUBLIC_ADDRESS, "10.0.0.1"]);
  await expect(fetched).rejects.toThrow("mixed.test is not a public address");
  expect(sent).toEqual([]);
});

test("a redirect to an address that is not public is refused", async () => {
  const sent = stubFetch(new Response(null, { status: 302, headers: { location: "http://127.0.0.1:8001/api/private" } }));
  await expect(fetchPublic(new URL(`http://${PUBLIC_ADDRESS}/`), {}, signal)).rejects.toThrow("127.0.0.1 is not a public address");
  expect(sent).toHaveLength(1);
});

test("each hop connects to the address that was checked, under the host's own name", async () => {
  const sent = stubFetch(new Response(null, { status: 301, headers: { location: "/next?a=1" } }), new Response("page"));
  let lookups = 0;
  const response = await fetchPublic(new URL("https://site.test:8443/"), { Accept: "text/html" }, signal, async () => {
    lookups += 1;
    return [PUBLIC_ADDRESS];
  });

  expect(await response.text()).toBe("page");
  expect(lookups).toBe(2);
  expect(sent.map(({ url }) => url)).toEqual([`https://${PUBLIC_ADDRESS}:8443/`, `https://${PUBLIC_ADDRESS}:8443/next?a=1`]);
  for (const { init } of sent) {
    expect(init).toMatchObject({ redirect: "manual", headers: { Accept: "text/html", Host: "site.test:8443" }, tls: { serverName: "site.test" } });
  }
});

test("a server that cannot be reached leaves the host's next address", async () => {
  const sent: string[] = [];
  globalThis.fetch = Object.assign(async (input: RequestInfo | URL) => {
    sent.push(String(input));
    if (sent.length === 1) throw new Error("ECONNRESET");
    return new Response("page");
  }, { preconnect: realFetch.preconnect });

  const response = await fetchPublic(new URL("https://site.test/"), {}, signal, async () => [PUBLIC_ADDRESS, "1.1.1.1"]);

  expect(await response.text()).toBe("page");
  expect(sent).toEqual([`https://${PUBLIC_ADDRESS}/`, "https://1.1.1.1/"]);
});

test("redirects without end are given up", async () => {
  stubFetch(...Array.from({ length: 20 }, () => new Response(null, { status: 302, headers: { location: "/" } })));
  await expect(fetchPublic(new URL(`http://${PUBLIC_ADDRESS}/`), {}, signal)).rejects.toThrow("More than 10 redirects");
});
