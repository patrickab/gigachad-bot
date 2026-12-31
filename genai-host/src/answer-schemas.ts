// The shapes of the answers genai-host gives the backend. `PYTHON_MODELS` names those the backend's Python models are
// generated from; genai-host's own answer types are the `Static` of these schemas.
import {
  arr, bool, int, lit, nullable, num, obj, oneOf, opt, recursive, str, union, type Schema, type Static, type StaticObject,
} from "harness-bridge/schema";

// The user memory

const topicNodeFields = { path: str(), descriptor: str(), factCount: int(), pinned: bool() };
type TopicNode = StaticObject<typeof topicNodeFields> & { children: TopicNode[] };
const topicNode = recursive<TopicNode>("TopicNode", (node) => obj({ ...topicNodeFields, children: arr(node) }));

const topicFact = obj({ id: str(), text: str(), at: str(), by: str(), why: str() });
const topic = obj({ path: str(), descriptor: str(), pinned: bool(), facts: arr(topicFact) });

const editApplied = obj({ ok: lit(true), id: opt(str()) });
const editFailed = obj({ ok: lit(false), code: str(), message: str() });
const editResults = obj({ results: arr(union([editApplied, editFailed])) });

// Terminals and previews

const runningTerminal = obj(
  { socketPath: str(), session: str() },
  { description: "The tmux server (its socket) and session that hold a thread's running processes." },
);
const runningTerminalAnswer = obj({ terminal: nullable(runningTerminal) });

const subagentRow = obj(
  {
    id: str(), title: str(), model: str(), state: oneOf(["queued", "running", "completed", "failed", "cancelled"]),
    createdAt: str(), endedAt: nullable(str()), error: nullable(str()),
  },
  { description: "A subagent a thread started; a completed one has a report." },
);
const subagentReport = obj({ text: str() });

const previewModels = obj(
  { model: str(), picked: arr(str()) },
  { description: "What a preview's model calls run on, as gateway ids: `model`, and the `picked` ones where they are asked for." },
);

// Logins

const loginMethod = oneOf(["key", "browser", "device_code"]);
const loginMethodChoice = obj({ method: loginMethod, label: str() });
const login = obj({
  id: str(),
  label: str(),
  state: oneOf(["signed_in", "signed_out", "expired"]),
  methods: arr(loginMethodChoice),
  canSignOut: bool(),
  note: nullable(str()),
});

const questionFields = { id: str(), message: str() };
const typedQuestion = obj({ ...questionFields, type: oneOf(["text", "secret", "pasted_address"]), placeholder: opt(str()) });
const questionOption = obj({ id: str(), label: str(), description: opt(str()) });
const selectQuestion = obj({ ...questionFields, type: lit("select"), options: arr(questionOption) });
const signInPage = obj({ url: str(), message: opt(str()) });
const deviceCode = obj({ code: str(), url: str(), expiresAt: opt(str()) });
const signInFlow = obj({
  id: str(),
  login: str(),
  state: oneOf(["running", "done", "failed", "cancelled"]),
  question: nullable(union([typedQuestion, selectQuestion])),
  page: nullable(signInPage),
  deviceCode: nullable(deviceCode),
  progress: nullable(str()),
  error: nullable(str()),
});

// The store

const storeKind = oneOf(["agent", "skill", "connector"]);
const storeItemFields = {
  kind: storeKind,
  catalogue: str(),
  entry: str(),
  name: str(),
  description: str(),
  source: str(),
  group: nullable(str()),
  url: nullable(str()),
  state: oneOf(["available", "installed", "update_available"]),
  installedId: nullable(str()),
};
const storeItem = obj(storeItemFields);
const storeBundleContents = obj({ skills: arr(str()), connectors: arr(str()) });
const unappliedField = obj({ field: str(), text: str() });
const storeItemDetail = obj({
  ...storeItemFields,
  contains: storeBundleContents,
  unapplied: arr(unappliedField),
  connection: nullable(str()),
  logins: arr(str()),
});
const storeItemPage = obj({ items: arr(storeItem), nextCursor: nullable(str()), notice: nullable(str()) });

const cheapAnswer = obj({
  text: str({ description: "The arguments of the model's tool call as JSON text, not checked against the contract." }),
  model: str({ description: "The model that answered." }),
  usd: nullable(num(), { description: "What the answer cost in dollars; null when unknown." }),
});

// The zettelkasten

const zettelkastenEntryFields = {
  name: str(),
  folder: str(),
  title: str(),
  summary: str(),
  tags: arr(str()),
  links: arr(str(), { description: "The names its text links to, existing notes or not." }),
  created: str({ description: 'The day it was written, "" when its header names none.' }),
  isUnread: bool(),
  updatedAt: str(),
  length: int({ description: "The characters of its text without the header." }),
};
const zettelkastenEntry = obj(zettelkastenEntryFields, {
  description: 'A note as the list shows it: `name` is its file name without `.md`, `folder` "" while it is unsorted.',
});
const zettelkastenNote = obj(
  { ...zettelkastenEntryFields, body: str(), source: str() },
  { description: "A note with its text; `source` is the whole file, YAML header included." },
);
const zettelkastenDone = obj({ ok: lit(true) });
const zettelkastenImage = obj(
  { reference: str() },
  { description: "An image stored for the notes; `reference` is the Markdown that shows it in any of them." },
);
const zettelkastenImageData = obj({ data: str({ description: "A PNG as base64." }) });

// Findings

const level = oneOf(["high", "medium", "small"]);
const findingImpact = oneOf(["critical", "high", "medium"]);
const explanationState = oneOf(["none", "waiting", "failed", "explained"]);
const panelSection = oneOf(["medium", "closedByExplainer"]);

const findingRefFields = { exploration: str(), id: str() };
const findingRef = obj(findingRefFields, {
  description: "One finding: its id is only unique within its exploration (`<repository>/explorations/<name>`).",
});
const solution = obj({ title: str(), description: str(), effort: str() });
const explanation = obj({
  problem: str(),
  impact: str(),
  solutions: arr(solution),
  recommended: int(),
  recommendation: str(),
});
const findingHead = obj({
  ...findingRefFields,
  number: str(),
  category: str(),
  impact: findingImpact,
  title: str(),
  place: str(),
  gain: nullable(level),
  complexity: nullable(level),
  sightings: int(),
  isOutdated: bool(),
  explanationState,
  explanation: nullable(explanation),
  closedReason: str(),
});
const fileEvidence = obj({ file: str(), line: int() });
const commandEvidence = obj({ command: str(), input: opt(str()), output: opt(str()) });
const findingDetails = obj({
  ...findingRefFields,
  number: str(),
  category: str(),
  impact: findingImpact,
  title: str(),
  problem: str(),
  evidence: arr(union([fileEvidence, commandEvidence])),
  gain: nullable(level),
  complexity: nullable(level),
  explanationState,
  explanation: nullable(explanation),
  proposedChange: str(),
  expectedGain: str(),
  addedComplexity: str(),
  task: str(),
  plan: str(),
  sightings: int(),
  isOutdated: bool(),
});
const findingDetailsList = obj({ findings: arr(findingDetails) });
const findingSection = obj(
  { refs: arr(findingRef), findings: nullable(arr(findingHead)) },
  { description: "`refs` holds every finding of the section in order; `findings` is null for a collapsed one nobody asked for." },
);
const categoryNumbers = obj({
  category: str(),
  reported: int(),
  fixed: int(),
  dismissed: int(),
  notReal: int(),
});
const findingsPanel = obj({
  scope: oneOf(["own", "repository"]),
  important: findingSection,
  medium: findingSection,
  closedByExplainer: findingSection,
  explorations: arr(str()),
  exploration: nullable(str()),
  explored: findingSection,
  categories: arr(categoryNumbers),
  isCleanUpRunning: bool(),
});
const acknowledged = obj({}, { description: "genai-host's `{}` answer to a write." });

/** What Python code reads, by class name. */
export const PYTHON_MODELS = {
  TopicNode: topicNode,
  TopicFact: topicFact,
  Topic: topic,
  EditApplied: editApplied,
  EditFailed: editFailed,
  EditResults: editResults,
  RunningTerminal: runningTerminal,
  RunningTerminalAnswer: runningTerminalAnswer,
  SubagentRow: subagentRow,
  SubagentReport: subagentReport,
  PreviewModels: previewModels,
  LoginMethod: loginMethod,
  LoginMethodChoice: loginMethodChoice,
  Login: login,
  TypedQuestion: typedQuestion,
  QuestionOption: questionOption,
  SelectQuestion: selectQuestion,
  SignInPage: signInPage,
  DeviceCode: deviceCode,
  SignInFlow: signInFlow,
  StoreKind: storeKind,
  StoreItem: storeItem,
  StoreBundleContents: storeBundleContents,
  UnappliedField: unappliedField,
  StoreItemDetail: storeItemDetail,
  StoreItemPage: storeItemPage,
  CheapAnswer: cheapAnswer,
  ZettelkastenEntry: zettelkastenEntry,
  ZettelkastenNote: zettelkastenNote,
  ZettelkastenDone: zettelkastenDone,
  ZettelkastenImage: zettelkastenImage,
  ZettelkastenImageData: zettelkastenImageData,
  Level: level,
  FindingImpact: findingImpact,
  ExplanationState: explanationState,
  PanelSection: panelSection,
  FindingRef: findingRef,
  Solution: solution,
  Explanation: explanation,
  FindingHead: findingHead,
  FileEvidence: fileEvidence,
  CommandEvidence: commandEvidence,
  FindingDetails: findingDetails,
  FindingDetailsList: findingDetailsList,
  FindingSection: findingSection,
  CategoryNumbers: categoryNumbers,
  FindingsPanel: findingsPanel,
  Acknowledged: acknowledged,
} satisfies Record<string, Schema>;

/** The type of the answer `PYTHON_MODELS` lists under `Name`. */
export type Answer<Name extends keyof typeof PYTHON_MODELS> = Static<(typeof PYTHON_MODELS)[Name]>;
