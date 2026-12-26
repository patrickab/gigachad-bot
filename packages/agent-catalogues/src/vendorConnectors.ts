// The hand-picked catalogue of connectors: remote MCP servers that the vendor of a service runs itself and that programs
// other than a fixed list of clients may connect to. The list is plain data; `vendorConnectors` offers it as a catalogue.
// - Take in an address only after `connectorAt` (harness-bridge) said how it signs in and the vendor's documentation
//   does not limit who may connect
// - A browser sign-in comes back to `http://127.0.0.1:<port>/callback`: leave out a service that refuses that address
// - A definition holds no secret, and its address no query string
// Used by `index.ts`.
import { createHash } from "node:crypto";
import { EngineError, parseConnector, type Connector, type ConnectorSignIn } from "harness-bridge";
import type { CatalogueEntry, LoadedContent, WholeCatalogue } from "./types";

const CATALOGUE_ID = "vendor-connectors";
const CATALOGUE_LABEL = "Hand-picked";
const VERSION_LENGTH = 16;
/** Asana compares redirect addresses exactly, so the port the owner registers there must not change. */
const ASANA_CALLBACK_PORT = 33419;

const NONE: ConnectorSignIn = { type: "none" };
const BROWSER: ConnectorSignIn = { type: "browser" };
const BEARER_KEY: ConnectorSignIn = { type: "key", header: "Authorization", prefix: "Bearer " };

type VendorConnector = {
  name: string;
  label: string;
  description: string;
  url: string;
  signIn: ConnectorSignIn;
  /** The vendor's page about the server. */
  page: string;
};

const VENDOR_CONNECTORS: readonly VendorConnector[] = [
  {
    name: "notion",
    label: "Notion",
    description: "Searches, reads and edits the pages and databases of a Notion workspace.",
    url: "https://mcp.notion.com/mcp",
    signIn: BROWSER,
    page: "https://developers.notion.com/guides/mcp/overview",
  },
  {
    name: "linear",
    label: "Linear",
    description: "Finds, creates and updates issues, projects and comments in Linear.",
    url: "https://mcp.linear.app/mcp",
    signIn: BROWSER,
    page: "https://linear.app/docs/mcp",
  },
  {
    name: "atlassian",
    label: "Atlassian",
    description: "Works with Jira issues, Confluence pages and other Atlassian Cloud apps.",
    url: "https://mcp.atlassian.com/v2/mcp",
    signIn: BROWSER,
    page: "https://developer.atlassian.com/cloud/rovo-mcp/",
  },
  {
    name: "asana",
    label: "Asana",
    description: "Reads and manages tasks and projects in Asana.",
    url: "https://mcp.asana.com/v2/mcp",
    signIn: { type: "browser", ownClient: { callbackPort: ASANA_CALLBACK_PORT } },
    page: "https://developers.asana.com/docs/integrating-with-asanas-mcp-server",
  },
  {
    name: "todoist",
    label: "Todoist",
    description: "Reads, adds and completes tasks and projects in Todoist.",
    url: "https://ai.todoist.net/mcp",
    signIn: BROWSER,
    page: "https://developer.todoist.com/api/v1/",
  },
  {
    name: "airtable",
    label: "Airtable",
    description: "Reads and changes the records and structure of Airtable bases.",
    url: "https://mcp.airtable.com/mcp",
    signIn: BROWSER,
    page: "https://support.airtable.com/articles/9897799762-using-the-airtable-mcp-server",
  },
  {
    name: "intercom",
    label: "Intercom",
    description: "Searches and works with the conversations, contacts and help content of an Intercom workspace.",
    url: "https://mcp.intercom.com/mcp",
    signIn: BROWSER,
    page: "https://developers.intercom.com/docs/guides/mcp",
  },
  {
    name: "box",
    label: "Box",
    description: "Searches, reads and manages the files stored in Box.",
    url: "https://mcp.box.com",
    signIn: { type: "browser", ownClient: {} },
    page: "https://developer.box.com/guides/box-mcp/setup",
  },
  {
    name: "miro",
    label: "Miro",
    description: "Reads and creates content on Miro boards.",
    url: "https://mcp.miro.com/",
    signIn: BROWSER,
    page: "https://developers.miro.com/docs/connecting-to-miro-mcp",
  },
  {
    name: "webflow",
    label: "Webflow",
    description: "Manages the pages, content and design of Webflow sites.",
    url: "https://mcp.webflow.com/mcp",
    signIn: BROWSER,
    page: "https://developers.webflow.com/mcp/reference/getting-started",
  },
  {
    name: "github",
    label: "GitHub",
    description: "Works with repositories, issues, pull requests and workflows on GitHub.",
    url: "https://api.githubcopilot.com/mcp/",
    signIn: BEARER_KEY,
    page: "https://github.com/github/github-mcp-server",
  },
  {
    name: "gitlab",
    label: "GitLab",
    description: "Works with projects, issues, merge requests and pipelines on GitLab.com.",
    url: "https://gitlab.com/api/v4/mcp",
    signIn: BROWSER,
    page: "https://docs.gitlab.com/user/model_context_protocol/mcp_server/",
  },
  {
    name: "sentry",
    label: "Sentry",
    description: "Investigates the errors, issues and traces that Sentry recorded.",
    url: "https://mcp.sentry.dev/mcp",
    signIn: BROWSER,
    page: "https://mcp.sentry.dev/",
  },
  {
    name: "posthog",
    label: "PostHog",
    description: "Queries product analytics, feature flags and experiments in PostHog.",
    url: "https://mcp.posthog.com/mcp",
    signIn: BROWSER,
    page: "https://posthog.com/docs/model-context-protocol",
  },
  {
    name: "supabase",
    label: "Supabase",
    description: "Manages Supabase projects, their databases and Edge Functions.",
    url: "https://mcp.supabase.com/mcp",
    signIn: BROWSER,
    page: "https://supabase.com/docs/guides/ai-tools/mcp",
  },
  {
    name: "neon",
    label: "Neon",
    description: "Manages Neon Postgres projects and branches and runs SQL on them.",
    url: "https://mcp.neon.tech/mcp",
    signIn: BROWSER,
    page: "https://neon.com/docs/ai/neon-mcp-server",
  },
  {
    name: "cloudflare",
    label: "Cloudflare",
    description: "Calls the Cloudflare API to manage the products of an account.",
    url: "https://mcp.cloudflare.com/mcp",
    signIn: BROWSER,
    page: "https://github.com/cloudflare/mcp",
  },
  {
    name: "netlify",
    label: "Netlify",
    description: "Creates, deploys and manages sites on Netlify.",
    url: "https://mcp.netlify.com/mcp",
    signIn: BROWSER,
    page: "https://docs.netlify.com/build/build-with-ai/agent-setup-guides/agent-setup-overview/",
  },
  {
    name: "stripe",
    label: "Stripe",
    description: "Reads and manages payments, customers and billing in Stripe and searches its documentation.",
    url: "https://mcp.stripe.com",
    signIn: BROWSER,
    page: "https://docs.stripe.com/mcp",
  },
  {
    name: "hugging-face",
    label: "Hugging Face",
    description: "Searches the models, datasets, Spaces and papers of the Hugging Face Hub and runs jobs there.",
    url: "https://huggingface.co/mcp",
    signIn: BEARER_KEY,
    page: "https://huggingface.co/docs/hub/agents-mcp",
  },
  {
    name: "context7",
    label: "Context7",
    description: "Looks up current documentation and code examples of programming libraries.",
    url: "https://mcp.context7.com/mcp",
    signIn: NONE,
    page: "https://context7.com/docs/resources/all-clients",
  },
  {
    name: "deepwiki",
    label: "DeepWiki",
    description: "Answers questions about public GitHub repositories from generated documentation.",
    url: "https://mcp.deepwiki.com/mcp",
    signIn: NONE,
    page: "https://docs.devin.ai/work-with-devin/deepwiki-mcp",
  },
  {
    name: "microsoft-learn",
    label: "Microsoft Learn",
    description: "Searches and reads Microsoft's official documentation and code samples.",
    url: "https://learn.microsoft.com/api/mcp",
    signIn: NONE,
    page: "https://learn.microsoft.com/en-us/training/support/mcp",
  },
  {
    name: "cloudflare-docs",
    label: "Cloudflare Docs",
    description: "Searches the Cloudflare developer documentation.",
    url: "https://docs.mcp.cloudflare.com/mcp",
    signIn: NONE,
    page: "https://developers.cloudflare.com/agents/model-context-protocol/cloudflare/servers-for-cloudflare/",
  },
  {
    name: "google-developer-knowledge",
    label: "Google Developer Knowledge",
    description: "Searches and reads Google's developer documentation, among it Android, Firebase and Google Cloud.",
    url: "https://developerknowledge.googleapis.com/mcp",
    signIn: { type: "key", header: "X-Goog-Api-Key", prefix: "" },
    page: "https://developers.google.com/knowledge/mcp",
  },
];

export function vendorConnectors(): WholeCatalogue {
  const offers = new Map(VENDOR_CONNECTORS.map((vendor) => [vendor.name, offerOf(vendor)]));
  return {
    id: CATALOGUE_ID,
    label: CATALOGUE_LABEL,
    kind: "connector",
    entries: async () => [...offers.values()].map((offer) => offer.entry),
    find: async (entry) => offers.get(entry)?.entry ?? null,
    load: async (entry): Promise<LoadedContent> => {
      const offer = offers.get(entry);
      if (!offer) throw new EngineError("not_found", `No hand-picked connector \`${entry}\``);
      return {
        content: { kind: "connector", connector: offer.connector },
        origin: offer.entry.origin,
        // Nothing was downloaded.
        release: async () => {},
      };
    },
  };
}

function offerOf({ url, page, ...definition }: VendorConnector): { entry: CatalogueEntry; connector: Connector } {
  const connector = parseConnector({ ...definition, connection: { type: "http", url } });
  const version = createHash("sha256").update(JSON.stringify(connector)).digest("hex").slice(0, VERSION_LENGTH);
  const entry: CatalogueEntry = {
    kind: "connector",
    name: connector.label,
    description: connector.description,
    origin: { catalogue: CATALOGUE_ID, entry: connector.name, version, label: CATALOGUE_LABEL, url: page },
    group: null,
    location: null,
  };
  return { entry, connector };
}
