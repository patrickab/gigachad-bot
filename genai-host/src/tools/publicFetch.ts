// `fetchPublic`: a GET that reaches the public internet only, for callers who may not read what this host can (chats).
// - Every hop's host is resolved here, refused unless all its addresses are public, and connected to by the checked
//   address, so a name that resolves differently a moment later gains nothing. TLS still verifies the host's name
// - Not public: loopback, private, link-local, shared (Tailscale's 100.64.0.0/10) and reserved ranges, every IPv6 range
//   but global unicast, IPv6 ranges that embed an IPv4 address, and the networks this host itself is in
import { lookup } from "node:dns/promises";
import { BlockList, isIP } from "node:net";
import { networkInterfaces } from "node:os";

type Resolve = (hostname: string) => Promise<string[]>;

const MAX_REDIRECTS = 10;
const REDIRECT_STATUSES = [301, 302, 303, 307, 308];
const RESERVED_IPV4: readonly [string, number][] = [
  ["0.0.0.0", 8], ["10.0.0.0", 8], ["100.64.0.0", 10], ["127.0.0.0", 8], ["169.254.0.0", 16], ["172.16.0.0", 12],
  ["192.0.0.0", 24], ["192.0.2.0", 24], ["192.88.99.0", 24], ["192.168.0.0", 16], ["198.18.0.0", 15],
  ["198.51.100.0", 24], ["203.0.113.0", 24], ["224.0.0.0", 4], ["240.0.0.0", 4],
];
/** Inside global unicast: Teredo and other protocol ranges, documentation, 6to4. */
const RESERVED_IPV6: readonly [string, number][] = [["2001::", 23], ["2001:db8::", 32], ["2002::", 16], ["3fff::", 20]];

const reserved = new BlockList();
for (const [network, prefix] of RESERVED_IPV4) reserved.addSubnet(network, prefix, "ipv4");
for (const [network, prefix] of RESERVED_IPV6) reserved.addSubnet(network, prefix, "ipv6");
const globalUnicast = new BlockList();
globalUnicast.addSubnet("2000::", 3, "ipv6");

export function isPublicAddress(address: string): boolean {
  const version = isIP(address);
  if (version === 0) return false;
  const family = version === 4 ? "ipv4" : "ipv6";
  if (family === "ipv6" && !globalUnicast.check(address, family)) return false;
  return !reserved.check(address, family) && !ownNetworks().check(address, family);
}

/** The networks of this host's interfaces, read each time: they change with the network it is in. */
function ownNetworks(): BlockList {
  const networks = new BlockList();
  for (const { address, cidr, family } of Object.values(networkInterfaces()).flatMap((entries) => entries ?? [])) {
    const type = family === "IPv4" ? "ipv4" : "ipv6";
    const prefix = Number(cidr?.split("/")[1]);
    if (prefix > 0) networks.addSubnet(address, prefix, type);
    else networks.addAddress(address, type);
  }
  return networks;
}

async function resolveAll(hostname: string): Promise<string[]> {
  const addresses = await lookup(hostname, { all: true, order: "ipv4first" });
  return addresses.map(({ address }) => address);
}

/** GET `url`, following redirects; throws when a hop is no http(s) URL or leads to an address that is not public. */
export async function fetchPublic(url: URL, headers: Record<string, string>, signal: AbortSignal, resolve: Resolve = resolveAll): Promise<Response> {
  let target = url;
  for (let redirects = 0; redirects <= MAX_REDIRECTS; redirects += 1) {
    const response = await fetchPinned(target, headers, signal, resolve);
    const location = response.headers.get("location");
    if (!REDIRECT_STATUSES.includes(response.status) || location === null) return response;
    await response.body?.cancel();
    target = new URL(location, target);
  }
  throw new Error(`More than ${MAX_REDIRECTS} redirects`);
}

async function fetchPinned(url: URL, headers: Record<string, string>, signal: AbortSignal, resolve: Resolve): Promise<Response> {
  if (!["http:", "https:"].includes(url.protocol)) throw new Error(`Not an http(s) URL: ${url.href}`);
  const hostname = url.hostname.replace(/^\[|\]$/g, "");
  const isLiteral = isIP(hostname) !== 0;
  const addresses = isLiteral ? [hostname] : await resolve(hostname);
  if (addresses.length === 0 || !addresses.every(isPublicAddress)) {
    throw new Error(`${url.hostname} is not a public address: chats read public web pages only`);
  }
  let failure: unknown;
  for (const address of addresses) {
    const pinned = new URL(url);
    pinned.hostname = isIP(address) === 6 ? `[${address}]` : address;
    try {
      return await fetch(pinned, {
        headers: { ...headers, Host: url.host },
        redirect: "manual",
        signal,
        // Connections are pooled by address, which hosts of one CDN share
        keepalive: false,
        ...(isLiteral ? {} : { tls: { serverName: hostname } }),
      });
    } catch (error) {
      if (signal.aborted) throw error;
      failure = error;
    }
  }
  throw failure;
}
