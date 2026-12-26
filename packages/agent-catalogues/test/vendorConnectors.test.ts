// The hand-picked connectors, read through their catalogue as the store reads it.
import { describe, expect, test } from "bun:test";
import { parseConnector, type Connector } from "harness-bridge";
import { vendorConnectors } from "../src/vendorConnectors";

const catalogue = vendorConnectors();
const entries = await catalogue.entries();

async function loadedConnector(entry: string): Promise<Connector> {
  const { content } = await catalogue.load(entry);
  if (content.kind !== "connector") throw new Error(`\`${entry}\` delivers a ${content.kind}`);
  return content.connector;
}

describe("vendor connectors", () => {
  test("entries and connector names are unique", async () => {
    const entryNames = entries.map((entry) => entry.origin.entry);
    const connectors = await Promise.all(entryNames.map(loadedConnector));
    // Names that differ only in `-` and `_` are the same name.
    const connectorNames = connectors.map((connector) => connector.name.replaceAll("_", "-"));

    expect(entryNames.length).toBeGreaterThan(0);
    expect(new Set(entryNames).size).toBe(entryNames.length);
    expect(new Set(connectorNames).size).toBe(connectorNames.length);
  });

  test.each(entries.map((entry) => [entry.origin.entry]))("%s is ready to install", async (name) => {
    const connector = await loadedConnector(name);
    expect(parseConnector(connector)).toEqual(connector);
    if (connector.connection.type !== "http") throw new Error("A vendor's server is remote");
    const address = new URL(connector.connection.url);
    expect(address.protocol).toBe("https:");
    expect(address.search).toBe("");
  });

  test.each(entries.map((entry) => [entry.origin.entry]))("load delivers %s as find names it", async (name) => {
    const found = await catalogue.find(name);
    const loaded = await catalogue.load(name);

    expect(loaded.origin).toEqual(found!.origin);
    expect((await loadedConnector(name)).label).toBe(found!.name);
  });
});
