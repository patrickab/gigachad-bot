// Conformance suite: a session's harness starts with exactly the agent definition it was created from.
// - Each definition part carries a unique marker the subject's `loadedDefinition()` turn must report back: system
//   prompt, context file content, skill frontmatter name, MCP server name; tools are checked by `subject.toolNames`
// - The system prompt and the context files must reach the harness as one text: the prompt, then one
//   `<project_instructions path="<absolute path>">` block per file in definition order (contract
//   `agent-definition-context`); two context files show the order, a path label and an unlabelled file fail it
// - Rejections: each built-in tool without a name on the harness, and `extras` on a harness that takes none, reject
//   `unsupported` with `field` and `harness`, before any session exists for the workspace
// - With `readsPiExtras`, an invalid `agentDirEntries` entry (`../x`, `/abs`, `settings.json`) rejects `invalid_input`
//   before any session exists for the workspace; so does an invalid `agentDirFiles` key (`../x`, `/abs`, `auth.json`,
//   `settings.json`, a key equal to an `agentDirEntries` entry of the same extras)
// - With the harness's capability `fork`, a fork reports its source's definition
// - With the harness's capability `toolLimit`, a session given one by `createSession` or `setAgent` starts with exactly
//   the allowed tools among two built-ins, two of an MCP server of the suite's own and one of `subject.toolLimit.extras`
// Skill and context files live in a temp directory of the suite's own. Uses the `Engine` contract only.
// The marked definition, its check, the loading turn and the refused parts are exported for suites that start or
// change a session's definition another way (session import, setAgent).
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type BuiltinTool,
  type Engine,
  type Json,
  type SessionId,
} from "harness-bridge";
import { createToolServer, type Tool } from "harness-bridge/tools";

import { useEngine, useHarnessCapabilities, type ConformanceSubject, type LoadedDefinition } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const LIMIT_SERVER_NAME = "conformance_limit";
const LIMIT_SERVER_TOOLS = ["kept_tool", "dropped_tool"];
export const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
export const BUILTIN_TOOLS = Object.keys({
  read: true,
  write: true,
  edit: true,
  bash: true,
  grep: true,
  find: true,
  ls: true,
  web_fetch: true,
  web_search: true,
  // `browser` is the engine's own tool, not the harness's: the browser suite checks it.
} satisfies Record<Exclude<BuiltinTool, "browser">, true>) as BuiltinTool[];
export const INVALID_AGENT_DIR_ENTRIES = ["../x", "/abs", "settings.json"];
/** Pi extras fields each holding one invalid `agentDirFiles` key; the last one's key equals its `agentDirEntries` entry. */
export const INVALID_AGENT_DIR_FILES_EXTRAS: { [key: string]: Json }[] = [
  ...["../x", "/abs", "auth.json", "settings.json"].map((path) => ({ agentDirFiles: { [path]: "" } })),
  { agentDirEntries: ["prompts"], agentDirFiles: { prompts: "" } },
];
export const UNTAKEN_EXTRAS = { conformance: true };

/** A definition whose every part carries a marker the harness must report back. */
export type MarkedDefinition = {
  agent: AgentDefinition;
  markers: string[];
  /** The system prompt followed by each context file's labelled block, as the harness must report it in one piece. */
  labelledInstructions: string;
  listedTools: string[];
  unlistedTool?: string;
};

export function registerDefinitionSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: agent definitions`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    let definitionFiles: string;

    beforeAll(async () => {
      definitionFiles = await mkdtemp(join(tmpdir(), "harness-bridge-definitions-"));
    });
    afterAll(async () => {
      if (definitionFiles) await rm(definitionFiles, { recursive: true, force: true });
    });

    const createSession = async (agent: AgentDefinition, workspace?: string) =>
      engine().createSession({
        agent,
        harness: subject.harness,
        model: subject.model,
        workspace: workspace ?? (await subject.workspace()),
      });

    const loadedDefinitionOf = (session: SessionId) => runLoadedDefinitionTurn(engine(), subject, session);

    const markedDefinition = () => writeMarkedDefinition(subject, definitionFiles);

    test("a session's harness loads its definition", async () => {
      const definition = await markedDefinition();
      const session = await createSession(definition.agent);

      expectLoadedDefinition(await loadedDefinitionOf(session.id), definition);
    }, TURN_TIMEOUT_MS);

    test("each built-in tool without a name on the harness rejects unsupported, field tools", async () => {
      const unnamedTools = BUILTIN_TOOLS.filter((tool) => subject.toolNames[tool] === undefined);
      for (const tool of unnamedTools) {
        await expectUnappliedField({ ...EMPTY_AGENT, tools: [tool] }, "tools");
      }
    });

    test("extras on a harness that takes none rejects unsupported, field extras", async () => {
      if (subject.extras !== undefined) return;
      await expectUnappliedField({ ...EMPTY_AGENT, extras: UNTAKEN_EXTRAS }, "extras");
    });

    test("invalid agentDirEntries reject invalid_input and leave no session", async () => {
      if (!subject.readsPiExtras) return;
      for (const entry of INVALID_AGENT_DIR_ENTRIES) {
        const workspace = await subject.workspace();
        const extras = { ...(subject.extras as { [key: string]: Json }), agentDirEntries: [entry] };
        const error = await createSession({ ...EMPTY_AGENT, extras }, workspace).then(
          () => undefined,
          (rejection: unknown) => rejection,
        );
        expect(error).toBeInstanceOf(EngineError);
        expect(error).toMatchObject({ code: "invalid_input" });
        expect((await engine().list({ workspace })).items).toEqual([]);
      }
    });

    test("invalid agentDirFiles keys reject invalid_input and leave no session", async () => {
      if (!subject.readsPiExtras) return;
      for (const invalidFields of INVALID_AGENT_DIR_FILES_EXTRAS) {
        const workspace = await subject.workspace();
        const extras = { ...(subject.extras as { [key: string]: Json }), ...invalidFields };
        const error = await createSession({ ...EMPTY_AGENT, extras }, workspace).then(
          () => undefined,
          (rejection: unknown) => rejection,
        );
        expect(error).toBeInstanceOf(EngineError);
        expect(error).toMatchObject({ code: "invalid_input" });
        expect((await engine().list({ workspace })).items).toEqual([]);
      }
    });

    test("a fork loads its source's definition", async () => {
      if (!harnessCapabilities().has("fork")) return;
      const definition = await markedDefinition();
      const source = await createSession(definition.agent);
      expectLoadedDefinition(await loadedDefinitionOf(source.id), definition);

      const forked = await engine().fork(source.id);

      expectLoadedDefinition(await loadedDefinitionOf(forked.id), definition);
    }, TURN_TIMEOUT_MS);

    test("a toolLimit leaves exactly the allowed tools of built-in, MCP and extras origin", async () => {
      if (!harnessCapabilities().has("toolLimit")) return;
      const { read, bash, kept, dropped, extrasTool, agent } = limitedAgent();
      const everyTool = [read, bash, kept, dropped, extrasTool];
      const server = await createToolServer({
        name: LIMIT_SERVER_NAME,
        engine: engine(),
        tools: LIMIT_SERVER_TOOLS.map(idleTool),
      });
      try {
        const loadedToolsWith = async (toolLimit: AgentDefinition["toolLimit"], givenBy: "createSession" | "setAgent") => {
          const grant = server.issue({ role: "conformance-limited", tools: LIMIT_SERVER_TOOLS });
          const limitedDefinition = { ...agent, mcpServers: [grant.mcpServer], toolLimit };
          const createdWith = givenBy === "createSession" ? limitedDefinition : { ...limitedDefinition, toolLimit: undefined };
          const session = await createSession(createdWith);
          await grant.bind(session.id);
          if (givenBy === "setAgent") await engine().setAgent(session.id, limitedDefinition);
          return (await loadedDefinitionOf(session.id)).tools.sort();
        };

        expect(await loadedToolsWith(undefined, "createSession")).toEqual(expect.arrayContaining(everyTool));
        const only = { only: [read, kept, extrasTool, "no_such_tool", "write"] };
        expect(await loadedToolsWith(only, "createSession")).toEqual([read, kept, extrasTool].sort());
        expect(await loadedToolsWith({ only: [read] }, "setAgent")).toEqual([read]);
        const except = { except: [bash, dropped, extrasTool, "no_such_tool"] };
        expect(await loadedToolsWith(except, "createSession")).toEqual([read, kept].sort());
      } finally {
        await server.close();
      }
    }, TURN_TIMEOUT_MS);

    /** A definition with two built-ins and the subject's extras tool, and the names of all its tools. */
    function limitedAgent() {
      const { toolNames, toolLimit } = subject;
      if (toolLimit === undefined || toolNames.read === undefined || toolNames.bash === undefined) {
        throw new Error(`${subject.name}: toolLimit needs subject.toolLimit and the tools read and bash`);
      }
      const [kept, dropped] = LIMIT_SERVER_TOOLS.map((tool) => toolLimit.mcpToolName(LIMIT_SERVER_NAME, tool));
      const agent: AgentDefinition = { ...EMPTY_AGENT, tools: ["read", "bash"], extras: toolLimit.extras };
      const { extrasTool } = toolLimit;
      return { read: toolNames.read, bash: toolNames.bash, kept: kept!, dropped: dropped!, extrasTool, agent };
    }

    /** `agent` rejects naming `field` and the harness, and no session exists for its workspace afterwards. */
    async function expectUnappliedField(agent: AgentDefinition, field: keyof AgentDefinition): Promise<void> {
      const workspace = await subject.workspace();
      const error = await createSession(agent, workspace).then(
        () => undefined,
        (rejection: unknown) => rejection,
      );
      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject({ code: "unsupported", field, harness: subject.harness });
      expect((await engine().list({ workspace })).items).toEqual([]);
    }
  });
}

/** A tool the suite only lists, never calls. */
function idleTool(name: string): Tool {
  return { name, description: "A conformance tool.", inputSchema: { type: "object" }, call: async () => ({ text: "" }) };
}

/** Runs the subject's `loadedDefinition()` turn on `session` and parses its one assistant message. */
export async function runLoadedDefinitionTurn(
  engine: Engine,
  subject: ConformanceSubject,
  session: SessionId,
): Promise<LoadedDefinition> {
  const message = [{ type: "text" as const, text: subject.scenarios.loadedDefinition() }];
  const turn = await engine.send(session, { message });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  const { items } = await engine.transcript(session);
  const replies = items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
  expect(replies).toHaveLength(1);
  return JSON.parse(replies[0]!) as LoadedDefinition;
}

/** Expects the harness to report every marker and listed tool of `definition`, and not its unlisted tool. */
export function expectLoadedDefinition(loaded: LoadedDefinition, definition: MarkedDefinition): void {
  for (const marker of definition.markers) expect(loaded.instructions).toContain(marker);
  expect(loaded.instructions).toContain(definition.labelledInstructions);
  expect(loaded.tools).toEqual(expect.arrayContaining(definition.listedTools));
  if (definition.unlistedTool !== undefined) expect(loaded.tools).not.toContain(definition.unlistedTool);
}

/** Writes a skill and two context files under `directory` and answers a definition using them, each part marked. */
export async function writeMarkedDefinition(subject: ConformanceSubject, directory: string): Promise<MarkedDefinition> {
  const marker = (part: string) => `marker-${part}-${crypto.randomUUID().slice(0, 8)}`;
  const markers = {
    systemPrompt: marker("system-prompt"),
    firstContextFile: marker("context-file"),
    secondContextFile: marker("context-file"),
    skill: marker("skill"),
    mcpServer: marker("mcp-server"),
  };

  const skillDirectory = join(directory, markers.skill);
  await mkdir(skillDirectory);
  const skillFrontmatter = `---\nname: ${markers.skill}\ndescription: A conformance skill.\n---\n`;
  await writeFile(join(skillDirectory, "SKILL.md"), `${skillFrontmatter}\nDo nothing.\n`);
  const contextFiles = [markers.firstContextFile, markers.secondContextFile].map((contextMarker) => ({
    path: join(directory, `${contextMarker}.md`),
    content: `Context: ${contextMarker}\n`,
  }));
  for (const { path, content } of contextFiles) await writeFile(path, content);
  const systemPrompt = `System prompt: ${markers.systemPrompt}`;
  const labelledBlocks = contextFiles.map(
    ({ path, content }) => `<project_instructions path="${path}">\n${content}\n</project_instructions>`,
  );

  // All named tools but the last are listed, so the last one shows that an unlisted tool stays off.
  const namedTools = Object.entries(subject.toolNames) as [BuiltinTool, string][];
  const listed = namedTools.slice(0, -1);
  const agent: AgentDefinition = {
    systemPrompt,
    tools: listed.map(([tool]) => tool),
    mcpServers: [{ name: markers.mcpServer, command: "/bin/true", args: [] }],
    skills: [{ name: markers.skill, path: skillDirectory }],
    contextFiles: contextFiles.map(({ path }) => ({ path })),
    ...(subject.extras === undefined ? {} : { extras: subject.extras }),
  };
  return {
    agent,
    markers: Object.values(markers),
    labelledInstructions: [systemPrompt, ...labelledBlocks].join("\n\n"),
    listedTools: listed.map(([, name]) => name),
    unlistedTool: namedTools.at(-1)?.[1],
  };
}
