# `factory/suite_times.py`

Measures how long each test suite of a check run takes and prints a report of the slowest tests and files.

The repository's check script, factory/gates.sh, wraps each suite's test command in it to record duration and CPU time. `factory/gates.sh --times` then prints the report of one run, which shows where test time goes and how much is spent outside the tests.

Consumes:
- The JUnit report the test runner writes beside the record, under the same name with `.xml`
- vitest's own log, for the time it spent on environment, setup and imports
- The name of the suite, from which the report derives the folder of its test paths

Provides:
- One time record per suite (`times-<suite>.json`) in the run's check-logs folder
- A report per suite: totals, load, share of the slowest tests, and the 40 slowest files and tests

Invariants:
- Measuring keeps the test command's exit code (128 plus the signal when it was killed); a record that cannot be written is only a note
- It uses the standard library only, because the report runs with whichever python3 is on PATH

Facts:
- Without a run name the newest run with records is chosen by the folder's name, not by its modification time
- Only a run of a whole suite records times; asking for a run without records ends with an error message
- A record or JUnit report that cannot be read is named and left out; the other suites are still reported
- File times are not comparable across runners: pytest gives none, so its files show the sum of their tests; vitest's include hooks but not environment, setup or imports; bun's include hooks and imports
- CPU time misses processes that tests detach, and for the Python suite also the PostgreSQL container

## Directory

- [`factory/`](../factory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MISSED_CPU`](#interface-MISSED_CPU) | constant | ×0 | ×0 |  | `factory/suite_times.py:31` |
| [`MISSED_PYTHON_CPU`](#interface-MISSED_PYTHON_CPU) | constant | ×0 | ×0 |  | `factory/suite_times.py:32` |
| [`SHOWN_ROWS`](#interface-SHOWN_ROWS) | constant | ×0 | ×0 |  | `factory/suite_times.py:29` |
| [`SLOWEST_SHARE`](#interface-SLOWEST_SHARE) | constant | ×0 | ×0 |  | `factory/suite_times.py:30` |
| [`SuiteRun`](#interface-SuiteRun) | class | ×0 | ×0 | What `measure` records of one test command. | `factory/suite_times.py:38-46` |
| [`SuiteTimes`](#interface-SuiteTimes) | class | ×0 | ×0 | A suite's run and its tests; `file_seconds` is empty when the runner measures no files. | `factory/suite_times.py:57-62` |
| [`TERMINAL_COLORS`](#interface-TERMINAL_COLORS) | constant | ×0 | ×0 |  | `factory/suite_times.py:34` |
| [`TestTime`](#interface-TestTime) | class | ×0 | ×0 |  | `factory/suite_times.py:50-53` |
| [`VITEST_PHASES`](#interface-VITEST_PHASES) | constant | ×0 | ×0 |  | `factory/suite_times.py:33` |
| [`chosen_run`](#interface-chosen_run) | function | ×0 | ×0 | The folder of run *name*, else of the newest run with a time record. | `factory/suite_times.py:193-202` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `factory/suite_times.py:224-235` |
| [`measure`](#interface-measure) | function | ×0 | ×0 | Run *command*, record its times and return its exit code. | `factory/suite_times.py:65-78` |
| [`print_files`](#interface-print_files) | function | ×0 | ×0 | Print the slowest test files, with what each spends outside its tests where the runner tells. | `factory/suite_times.py:148-161` |
| [`print_slowest`](#interface-print_slowest) | function | ×0 | ×0 |  | `factory/suite_times.py:164-171` |
| [`print_suites`](#interface-print_suites) | function | ×0 | ×0 |  | `factory/suite_times.py:174-184` |
| [`print_summary`](#interface-print_summary) | function | ×0 | ×0 | Print the totals of *suites*, which ran side by side or in turn. | `factory/suite_times.py:117-141` |
| [`read_suite`](#interface-read_suite) | function | ×0 | ×0 | Read a suite's record and the JUnit report beside it. | `factory/suite_times.py:100-110` |
| [`read_test`](#interface-read_test) | function | ×0 | ×0 |  | `factory/suite_times.py:86-97` |
| [`report`](#interface-report) | function | ×0 | ×0 | Print the times of one run, slowest first; a broken record is named and left out. | `factory/suite_times.py:205-221` |
| [`share`](#interface-share) | function | ×0 | ×0 |  | `factory/suite_times.py:113-114` |
| [`suite_folder`](#interface-suite_folder) | function | ×0 | ×0 | The folder the paths in a suite's JUnit report start in, relative to the repository. | `factory/suite_times.py:81-83` |
| [`tests_total`](#interface-tests_total) | function | ×0 | ×0 |  | `factory/suite_times.py:144-145` |
| [`vitest_phases`](#interface-vitest_phases) | function | ×0 | ×0 | What vitest spent on environment, setup and import: only the last lines of its log say so. | `factory/suite_times.py:187-190` |

<a id="interface-MISSED_CPU"></a>

**`MISSED_CPU`** · `factory/suite_times.py:31` · constant · ×0 files · ×0 uses

```python
MISSED_CPU
```

<a id="interface-MISSED_PYTHON_CPU"></a>

**`MISSED_PYTHON_CPU`** · `factory/suite_times.py:32` · constant · ×0 files · ×0 uses

```python
MISSED_PYTHON_CPU
```

<a id="interface-SHOWN_ROWS"></a>

**`SHOWN_ROWS`** · `factory/suite_times.py:29` · constant · ×0 files · ×0 uses

```python
SHOWN_ROWS
```

<a id="interface-SLOWEST_SHARE"></a>

**`SLOWEST_SHARE`** · `factory/suite_times.py:30` · constant · ×0 files · ×0 uses

```python
SLOWEST_SHARE
```

<a id="interface-SuiteRun"></a>

**`SuiteRun`** · `factory/suite_times.py:38-46` · class · ×0 files · ×0 uses

```python
class SuiteRun
```

What `measure` records of one test command.

<a id="interface-SuiteTimes"></a>

**`SuiteTimes`** · `factory/suite_times.py:57-62` · class · ×0 files · ×0 uses

```python
class SuiteTimes
```

A suite's run and its tests; `file_seconds` is empty when the runner measures no files.

<a id="interface-TERMINAL_COLORS"></a>

**`TERMINAL_COLORS`** · `factory/suite_times.py:34` · constant · ×0 files · ×0 uses

```python
TERMINAL_COLORS
```

<a id="interface-TestTime"></a>

**`TestTime`** · `factory/suite_times.py:50-53` · class · ×0 files · ×0 uses

```python
class TestTime
```

<a id="interface-VITEST_PHASES"></a>

**`VITEST_PHASES`** · `factory/suite_times.py:33` · constant · ×0 files · ×0 uses

```python
VITEST_PHASES
```

<a id="interface-chosen_run"></a>

**`chosen_run`** · `factory/suite_times.py:193-202` · function · ×0 files · ×0 uses

```python
def chosen_run(check_logs: Path, name: str | None) -> Path
```

The folder of run *name*, else of the newest run with a time record.

<a id="interface-main"></a>

**`main`** · `factory/suite_times.py:224-235` · function · ×0 files · ×0 uses

```python
def main(arguments: list[str]) -> int
```

<a id="interface-measure"></a>

**`measure`** · `factory/suite_times.py:65-78` · function · ×0 files · ×0 uses

```python
def measure(record: Path, suite: str, workers: int, command: list[str]) -> int
```

Run *command*, record its times and return its exit code.

<a id="interface-print_files"></a>

**`print_files`** · `factory/suite_times.py:148-161` · function · ×0 files · ×0 uses

```python
def print_files(suites: list[SuiteTimes]) -> None
```

Print the slowest test files, with what each spends outside its tests where the runner tells.

<a id="interface-print_slowest"></a>

**`print_slowest`** · `factory/suite_times.py:164-171` · function · ×0 files · ×0 uses

```python
def print_slowest(title: str, rows: Iterable[tuple[float, str]]) -> None
```

<a id="interface-print_suites"></a>

**`print_suites`** · `factory/suite_times.py:174-184` · function · ×0 files · ×0 uses

```python
def print_suites(name: str, suites: list[SuiteTimes], run_folder: Path) -> None
```

<a id="interface-print_summary"></a>

**`print_summary`** · `factory/suite_times.py:117-141` · function · ×0 files · ×0 uses

```python
def print_summary(name: str, suites: list[SuiteTimes]) -> None
```

Print the totals of *suites*, which ran side by side or in turn.

<a id="interface-read_suite"></a>

**`read_suite`** · `factory/suite_times.py:100-110` · function · ×0 files · ×0 uses

```python
def read_suite(record: Path) -> SuiteTimes
```

Read a suite's record and the JUnit report beside it.

<a id="interface-read_test"></a>

**`read_test`** · `factory/suite_times.py:86-97` · function · ×0 files · ×0 uses

```python
def read_test(case: ElementTree.Element, suite: str) -> TestTime
```

<a id="interface-report"></a>

**`report`** · `factory/suite_times.py:205-221` · function · ×0 files · ×0 uses

```python
def report(check_logs: Path, name: str | None) -> None
```

Print the times of one run, slowest first; a broken record is named and left out.

<a id="interface-share"></a>

**`share`** · `factory/suite_times.py:113-114` · function · ×0 files · ×0 uses

```python
def share(part: float, whole: float) -> str
```

<a id="interface-suite_folder"></a>

**`suite_folder`** · `factory/suite_times.py:81-83` · function · ×0 files · ×0 uses

```python
def suite_folder(suite: str) -> str
```

The folder the paths in a suite's JUnit report start in, relative to the repository.

<a id="interface-tests_total"></a>

**`tests_total`** · `factory/suite_times.py:144-145` · function · ×0 files · ×0 uses

```python
def tests_total(suite: SuiteTimes) -> float
```

<a id="interface-vitest_phases"></a>

**`vitest_phases`** · `factory/suite_times.py:187-190` · function · ×0 files · ×0 uses

```python
def vitest_phases(log: Path) -> str
```

What vitest spent on environment, setup and import: only the last lines of its log say so.
