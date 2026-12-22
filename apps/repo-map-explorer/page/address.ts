// Normalises an explorer server address as a user pastes it into the absolute page URL the app's window loads.
// - Pure; the app's prompt page (main.ts) calls it before storing an address, the Rust side only rechecks its shape
// - The result always ends with `/`: the explorer requests everything relative to its page (contract
//   explorer-page-embedding), so a path prefix of a reverse proxy works only with the slash
const WEB_PROTOCOLS = ["http:", "https:"];
const HAS_SCHEME = /^[a-z][a-z\d+.-]*:\/\//i;
// Whitespace, quotes, backticks and angle brackets a pasted address (e.g. from Markdown) often carries around it
const WRAPPING = /^[\s`'"<>]+|[\s`'"<>]+$/g;

/** `input` as `http(s)://host[:port]/[path/]`: https when no scheme is given, query and fragment dropped. */
export function normalizeServerAddress(input: string): string {
  const unwrapped = input.replace(WRAPPING, "");
  const withScheme = HAS_SCHEME.test(unwrapped) ? unwrapped : `https://${unwrapped}`;
  const url = parseUrl(withScheme);
  if (url === null || url.hostname === "") {
    throw new Error(`Not a server address: "${input}"; expected one such as https://host.tailnet.ts.net/`);
  }
  if (!WEB_PROTOCOLS.includes(url.protocol)) {
    throw new Error(`A server address is http or https, got "${input}"`);
  }
  const path = url.pathname.endsWith("/") ? url.pathname : `${url.pathname}/`;
  return `${url.origin}${path}`;
}

function parseUrl(text: string): URL | null {
  try {
    return new URL(text);
  } catch {
    return null;
  }
}
