/**
 * A whole-map read is the same whether its files are extracted on parse workers or on the calling thread
 * (contract parallel-parse): the snapshot's JSON of a cold read with `REPO_MAP_PARSE_WORKERS=2` equals that of `=0`.
 */
import { afterEach, expect, test } from "bun:test";
import { MIN_FILES_FOR_WORKERS, WORKERS_SETTING } from "../analysis/pool.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { readRepository } from "./snapshot.ts";

const LANGUAGE_COUNT = 4;
const FILES_PER_LANGUAGE = Math.ceil(MIN_FILES_FOR_WORKERS / LANGUAGE_COUNT);
const HostWorker = globalThis.Worker;
const previousSetting = process.env[WORKERS_SETTING];

afterEach(() => {
  globalThis.Worker = HostWorker;
  if (previousSetting === undefined) delete process.env[WORKERS_SETTING];
  else process.env[WORKERS_SETTING] = previousSetting;
  cleanUpTestWorld();
});

/** A committed repository of JavaScript, TypeScript, TSX and Python files importing each other within and across languages. */
function createMixedRepository(): string {
  const repositoryDir = createRepository();
  for (let index = 0; index < FILES_PER_LANGUAGE; index += 1) {
    const previous = Math.max(index - 1, 0);
    writeRepositoryFile(repositoryDir, `web/util${index}.js`, `import { util${previous} } from "./util${previous}.js";\nexport function util${index}() { return util${previous}; }\n`);
    writeRepositoryFile(
      repositoryDir,
      `web/model${index}.ts`,
      `/** Model ${index}. */\nimport { util${index} } from "./util${index}.js";\nimport type { Model${previous} } from "./model${previous}";\nexport interface Model${index} { value: number }\nexport const model${index} = util${index};\n`,
    );
    writeRepositoryFile(
      repositoryDir,
      `web/View${index}.tsx`,
      `import { model${index} } from "./model${index}";\nimport { View${previous} } from "./View${previous}";\nexport function View${index}() { return <View${previous} model={model${index}} />; }\n`,
    );
    writeRepositoryFile(repositoryDir, `py/pkg/mod${index}.py`, `"""Module ${index}."""\nfrom py.pkg.mod${previous} import run${previous}\n\n\ndef run${index}():\n    return run${previous}()\n`);
  }
  writeRepositoryFile(repositoryDir, "py/pkg/__init__.py", "");
  commitAll(repositoryDir, "mixed languages");
  return repositoryDir;
}

async function coldReadJson(repositoryDir: string, workersSetting: string): Promise<string> {
  process.env[WORKERS_SETTING] = workersSetting;
  return JSON.stringify(await readRepository(repositoryDir, { root: createTemporaryDirectory() }));
}

test("a cold read on parse workers gives the same snapshot as a cold read on the calling thread", async () => {
  const repositoryDir = createMixedRepository();
  let startedWorkerCount = 0;
  globalThis.Worker = class CountedWorker extends HostWorker {
    constructor(...parameters: ConstructorParameters<typeof Worker>) {
      super(...parameters);
      startedWorkerCount += 1;
    }
  };

  const onCallingThread = await coldReadJson(repositoryDir, "0");
  expect(startedWorkerCount).toBe(0);
  const onWorkers = await coldReadJson(repositoryDir, "2");
  expect(startedWorkerCount).toBe(2);
  expect(onWorkers).toEqual(onCallingThread);
});
