"""The files scripts/sync-factory-answers.sh generates and copies, run in a small checkout with a stand-in package."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.shell import REPOSITORY

SCRIPT = "scripts/sync-factory-answers.sh"
PACKAGE = "packages/agent-factory/src"
COPIES = "src/frontend/lib/factory-answers"
GENERATOR = "packages/agent-factory/scripts/generate-models.ts"
TABLES_GENERATOR = "packages/agent-factory/scripts/generate-answer-tables.ts"
FRONTEND_CONFIG = "src/frontend/tsconfig.json"
FRONTEND_ANSWERS = "src/frontend/lib/domain/factoryAnswers.ts"
ANSWER_TABLES = f"{COPIES}/answer-tables.ts"
GENERATED_TYPES = f"{PACKAGE}/generated-answers.ts"
GENERATED_MODELS = "src/lib/factory_client/generated_models.py"
AGENT_CONTRACTS = "agents/contracts/index.ts"
GENAI_HOST_SCHEMAS = "genai-host/src/answer-schemas.ts"
GENAI_HOST_MODELS = "src/lib/model_access/generated_models.py"
GENERATED_FILES = (GENERATED_MODELS, GENAI_HOST_MODELS, GENERATED_TYPES)
SCHEMAS = """
const answer = { type: "object", properties: { text: { type: "string" } }, required: ["text"] };
export const PYTHON_MODELS = { Answer: answer };
export const PUBLISHED_TYPES = { Answer: answer };
"""
SOURCES = {
    GENAI_HOST_SCHEMAS: 'export const PYTHON_MODELS = { Note: { type: "object", properties: { text: { type: "string" } } } };\n',
    f"{PACKAGE}/answer-schemas.ts": SCHEMAS,
    AGENT_CONTRACTS: 'export const PYTHON_MODELS = { Finding: { type: "object", properties: { text: { type: "string" } } } };\n',
    f"{PACKAGE}/answers.ts": "export type Answer = string;\n",
    f"{PACKAGE}/answer-samples.ts": 'export const SAMPLE = "answer";\n',
    f"{PACKAGE}/detail-text.ts": 'export const HEADING = "detail";\n',
    f"{PACKAGE}/cli.ts": 'console.log(JSON.stringify({ "tasks.list": {} }));\n',
    FRONTEND_ANSWERS: (
        'import type { Answer } from "agent-factory/answers";\n'
        'export interface FactoryAnswers { "tasks.list": { answer: Answer } }\n'
    ),
}


def sync(checkout: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", SCRIPT, *arguments], cwd=checkout, text=True, capture_output=True, check=False)


def files_of(checkout: Path) -> dict[Path, str]:
    return {path: path.read_text() for path in checkout.rglob("*") if path.is_file()}


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A checkout with a stand-in for the factory's package and fresh copies of what it publishes."""
    for name, content in SOURCES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content)
    (tmp_path / COPIES).mkdir(parents=True)
    for models in (GENERATED_MODELS, GENAI_HOST_MODELS):
        (tmp_path / models).parent.mkdir(parents=True)
    for copied in (SCRIPT, GENERATOR, TABLES_GENERATOR, FRONTEND_CONFIG):
        (tmp_path / copied).parent.mkdir(exist_ok=True)
        shutil.copy(REPOSITORY / copied, tmp_path / copied)
    (tmp_path / "node_modules").symlink_to(REPOSITORY / "node_modules")
    written = sync(tmp_path)
    assert written.returncode == 0, written.stderr
    return tmp_path


@pytest.mark.parametrize(
    ("changed", "stale"),
    [
        (f"{PACKAGE}/answer-schemas.ts", {GENERATED_MODELS, GENERATED_TYPES}),
        (AGENT_CONTRACTS, {GENERATED_MODELS}),
        (GENAI_HOST_SCHEMAS, {GENAI_HOST_MODELS}),
        (GENERATED_MODELS, {GENERATED_MODELS}),
        (GENAI_HOST_MODELS, {GENAI_HOST_MODELS}),
        (GENERATED_TYPES, {GENERATED_TYPES}),
    ],
    ids=["factory schemas", "agents' contracts", "genai-host schemas", "factory models", "genai-host models", "published types"],
)
def test_the_check_names_each_stale_generated_file_and_writes_nothing_until_a_sync_repairs_it(checkout, changed, stale) -> None:
    (checkout / changed).write_text((checkout / changed).read_text().replace("text", "title"))
    files_before = files_of(checkout)

    check = sync(checkout, "--check")

    assert check.returncode == 1
    assert {path for path in GENERATED_FILES if f"{path} is stale" in check.stdout} == stale
    assert files_of(checkout) == files_before

    assert sync(checkout).returncode == 0
    assert sync(checkout, "--check").returncode == 0


def test_the_check_tables_follow_the_factorys_and_the_frontends_types(checkout) -> None:
    (checkout / PACKAGE / "answers.ts").write_text("export type Answer = string | null;\n")
    (checkout / FRONTEND_ANSWERS).write_text(
        'import type { Answer } from "agent-factory/answers";\n'
        'export interface FactoryAnswers { "tasks.list": Partial<Record<"b" | "a", number>> & { answer: Answer } }\n'
    )

    assert f"{ANSWER_TABLES} is stale" in sync(checkout, "--check").stdout
    assert sync(checkout).returncode == 0
    fields = [line.strip() for line in (checkout / ANSWER_TABLES).read_text().splitlines() if line.startswith('  "')]
    assert fields[:-1] == ['"a": { optional: "number" },', '"b": { optional: "number" },', '"answer": { nullable: "string" },']


def test_a_type_that_does_not_resolve_fails_instead_of_being_left_unchecked(checkout) -> None:
    (checkout / PACKAGE / "answers.ts").write_text("export type Renamed = string;\n")

    written = sync(checkout)

    assert written.returncode != 0
    assert "tasks.list.answer: no table" in written.stderr


def test_fresh_copies_pass_the_check(checkout) -> None:
    check = sync(checkout, "--check")

    assert check.returncode == 0, check.stdout + check.stderr


@pytest.mark.parametrize(
    ("changed", "stale_copy"),
    [
        (f"{PACKAGE}/answers.ts", "answers.ts"),
        (f"{PACKAGE}/answer-samples.ts", "answer-samples.ts"),
        (f"{PACKAGE}/detail-text.ts", "detail-text.ts"),
        (f"{PACKAGE}/cli.ts", "actions.json"),
        (f"{COPIES}/answers.ts", "answers.ts"),
        (f"{COPIES}/actions.json", "actions.json"),
        (f"{PACKAGE}/cli.ts", "action-names.ts"),
        (f"{COPIES}/action-names.ts", "action-names.ts"),
    ],
)
def test_the_check_names_a_stale_copy_and_writes_nothing_until_a_sync_repairs_it(checkout, changed, stale_copy) -> None:
    if changed.endswith("cli.ts"):
        (checkout / changed).write_text('console.log(JSON.stringify({ "tasks.get": {} }));\n')
    else:
        with (checkout / changed).open("a") as changed_file:
            changed_file.write("\n")
    files_before = files_of(checkout)

    check = sync(checkout, "--check")

    assert check.returncode == 1
    assert f"{COPIES}/{stale_copy} is stale" in check.stdout
    assert files_of(checkout) == files_before

    assert sync(checkout).returncode == 0
    assert sync(checkout, "--check").returncode == 0
