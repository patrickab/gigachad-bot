# `scripts/migrate_memory.py`

One-time move of every login's old memories (the Postgres `memory/*` documents) into its memory-store root.

## Directory

- [`scripts/`](../scripts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_GLOBAL_TOPICS`](#interface-DEFAULT_GLOBAL_TOPICS) | constant | ×0 | ×0 |  | `scripts/migrate_memory.py:49-52` |
| [`FALLBACK_TOPIC`](#interface-FALLBACK_TOPIC) | constant | ×0 | ×0 |  | `scripts/migrate_memory.py:53` |
| [`GLOBAL_FACTS_KEY`](#interface-GLOBAL_FACTS_KEY) | constant | ×0 | ×0 |  | `scripts/migrate_memory.py:45` |
| [`GLOBAL_TOPICS_KEY`](#interface-GLOBAL_TOPICS_KEY) | constant | ×0 | ×0 |  | `scripts/migrate_memory.py:44` |
| [`LoginPlan`](#interface-LoginPlan) | class | ×0 | ×0 |  | `scripts/migrate_memory.py:81-86` |
| [`MISSING_CODES`](#interface-MISSING_CODES) | constant | ×0 | ×0 |  | `scripts/migrate_memory.py:55` |
| [`OldDocument`](#interface-OldDocument) | class | ×0 | ×0 | One old fact document, its topics document and the memories its facts go to. | `scripts/migrate_memory.py:72-77` |
| [`PROJECTS_PREFIX`](#interface-PROJECTS_PREFIX) | constant | ×0 | ×0 |  | `scripts/migrate_memory.py:46` |
| [`PlannedMemory`](#interface-PlannedMemory) | class | ×0 | ×0 |  | `scripts/migrate_memory.py:64-68` |
| [`SEGMENT`](#interface-SEGMENT) | constant | ×0 | ×0 |  | `scripts/migrate_memory.py:54` |
| [`Unparsable`](#interface-Unparsable) | class | ×0 | ×0 | An old document that is not the shape the old store wrote. | `scripts/migrate_memory.py:59-60` |
| [`WATERMARKS_KEY`](#interface-WATERMARKS_KEY) | constant | ×0 | ×0 |  | `scripts/migrate_memory.py:48` |
| [`delete_migrated`](#interface-delete_migrated) | function | ×0 | ×0 | Delete the migrated fact and topics documents and the watermarks; `memory/` itself once nothing is left in it. | `scripts/migrate_memory.py:231-240` |
| [`login_plan`](#interface-login_plan) | function | ×0 | ×0 |  | `scripts/migrate_memory.py:129-155` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `scripts/migrate_memory.py:243-251` |
| [`memory_path`](#interface-memory_path) | function | ×0 | ×0 | A topic name as one memory path segment: kept when the store takes it as a memory, else slugged. | `scripts/migrate_memory.py:89-93` |
| [`migrate`](#interface-migrate) | function | ×0 | ×0 | Migrate (or with *dry_run* only print) every login's old memories; *delete_old* then drops the documents fully migrated. | `scripts/migrate_memory.py:202-228` |
| [`migrate_memory`](#interface-migrate_memory) | function | ×0 | ×0 | Add the facts *memory* lacks in *root*; True when all its facts are (or, with *dry_run*, would be) present. | `scripts/migrate_memory.py:184-199` |
| [`missing_facts`](#interface-missing_facts) | function | ×0 | ×0 | The planned facts whose text the target memory lacks, and whether the memory exists; raises MemoryStoreError when the… | `scripts/migrate_memory.py:162-171` |
| [`planned_memories`](#interface-planned_memories) | function | ×0 | ×0 | One memory per topic that has facts, its facts in their stored (relevance) order; raises Unparsable. | `scripts/migrate_memory.py:96-111` |
| [`usable_memory_store`](#interface-usable_memory_store) | function | ×0 | ×0 | *name* when chats can address it as a project's memory_store (`memory_context.memory_prompt`), else None. | `scripts/migrate_memory.py:114-116` |
| [`write`](#interface-write) | function | ×0 | ×0 | Add *texts*, least relevant first, so the most relevant ends up the newest; a new memory gets the description. | `scripts/migrate_memory.py:174-181` |

<a id="interface-DEFAULT_GLOBAL_TOPICS"></a>

**`DEFAULT_GLOBAL_TOPICS`** · `scripts/migrate_memory.py:49-52` · constant · ×0 files · ×0 uses

```python
DEFAULT_GLOBAL_TOPICS
```

<a id="interface-FALLBACK_TOPIC"></a>

**`FALLBACK_TOPIC`** · `scripts/migrate_memory.py:53` · constant · ×0 files · ×0 uses

```python
FALLBACK_TOPIC
```

<a id="interface-GLOBAL_FACTS_KEY"></a>

**`GLOBAL_FACTS_KEY`** · `scripts/migrate_memory.py:45` · constant · ×0 files · ×0 uses

```python
GLOBAL_FACTS_KEY
```

<a id="interface-GLOBAL_TOPICS_KEY"></a>

**`GLOBAL_TOPICS_KEY`** · `scripts/migrate_memory.py:44` · constant · ×0 files · ×0 uses

```python
GLOBAL_TOPICS_KEY
```

<a id="interface-LoginPlan"></a>

**`LoginPlan`** · `scripts/migrate_memory.py:81-86` · class · ×0 files · ×0 uses

```python
class LoginPlan
```

<a id="interface-MISSING_CODES"></a>

**`MISSING_CODES`** · `scripts/migrate_memory.py:55` · constant · ×0 files · ×0 uses

```python
MISSING_CODES
```

<a id="interface-OldDocument"></a>

**`OldDocument`** · `scripts/migrate_memory.py:72-77` · class · ×0 files · ×0 uses

```python
class OldDocument
```

One old fact document, its topics document and the memories its facts go to.

<a id="interface-PROJECTS_PREFIX"></a>

**`PROJECTS_PREFIX`** · `scripts/migrate_memory.py:46` · constant · ×0 files · ×0 uses

```python
PROJECTS_PREFIX
```

<a id="interface-PlannedMemory"></a>

**`PlannedMemory`** · `scripts/migrate_memory.py:64-68` · class · ×0 files · ×0 uses

```python
class PlannedMemory
```

<a id="interface-SEGMENT"></a>

**`SEGMENT`** · `scripts/migrate_memory.py:54` · constant · ×0 files · ×0 uses

```python
SEGMENT
```

<a id="interface-Unparsable"></a>

**`Unparsable`** · `scripts/migrate_memory.py:59-60` · class · ×0 files · ×0 uses

```python
class Unparsable(Exception)
```

An old document that is not the shape the old store wrote.

<a id="interface-WATERMARKS_KEY"></a>

**`WATERMARKS_KEY`** · `scripts/migrate_memory.py:48` · constant · ×0 files · ×0 uses

```python
WATERMARKS_KEY
```

<a id="interface-delete_migrated"></a>

**`delete_migrated`** · `scripts/migrate_memory.py:231-240` · function · ×0 files · ×0 uses

```python
def delete_migrated(docs: PostgresDataStore, migrated: list[OldDocument], *, dry_run: bool, out: Any) -> None
```

Delete the migrated fact and topics documents and the watermarks; `memory/` itself once nothing is left in it.

<a id="interface-login_plan"></a>

**`login_plan`** · `scripts/migrate_memory.py:129-155` · function · ×0 files · ×0 uses

```python
def login_plan(scope: UserScope, login: str, root: Path) -> LoginPlan
```

<a id="interface-main"></a>

**`main`** · `scripts/migrate_memory.py:243-251` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-memory_path"></a>

**`memory_path`** · `scripts/migrate_memory.py:89-93` · function · ×0 files · ×0 uses

```python
def memory_path(topic: str) -> str
```

A topic name as one memory path segment: kept when the store takes it as a memory, else slugged.

<a id="interface-migrate"></a>

**`migrate`** · `scripts/migrate_memory.py:202-228` · function · ×0 files · ×0 uses

```python
def migrate(pool: ConnectionPool[Any], host_login: str, *, dry_run: bool, delete_old: bool, out: Any = sys.stdout) -> list[LoginPlan]
```

Migrate (or with *dry_run* only print) every login's old memories; *delete_old* then drops the documents fully migrated.

<a id="interface-migrate_memory"></a>

**`migrate_memory`** · `scripts/migrate_memory.py:184-199` · function · ×0 files · ×0 uses

```python
def migrate_memory(root: Path, memory: PlannedMemory, *, dry_run: bool, out: Any) -> bool
```

Add the facts *memory* lacks in *root*; True when all its facts are (or, with *dry_run*, would be) present.

<a id="interface-missing_facts"></a>

**`missing_facts`** · `scripts/migrate_memory.py:162-171` · function · ×0 files · ×0 uses

```python
def missing_facts(root: Path, memory: PlannedMemory) -> tuple[list[str], bool]
```

The planned facts whose text the target memory lacks, and whether the memory exists; raises MemoryStoreError
when the target cannot be read (corrupt, not a memory).

<a id="interface-planned_memories"></a>

**`planned_memories`** · `scripts/migrate_memory.py:96-111` · function · ×0 files · ×0 uses

```python
def planned_memories(memory_store: str, topics: object, facts: object) -> list[PlannedMemory]
```

One memory per topic that has facts, its facts in their stored (relevance) order; raises Unparsable.

<a id="interface-usable_memory_store"></a>

**`usable_memory_store`** · `scripts/migrate_memory.py:114-116` · function · ×0 files · ×0 uses

```python
def usable_memory_store(name: str | None) -> str | None
```

*name* when chats can address it as a project's memory_store (`memory_context.memory_prompt`), else None.

<a id="interface-write"></a>

**`write`** · `scripts/migrate_memory.py:174-181` · function · ×0 files · ×0 uses

```python
def write(root: Path, memory: PlannedMemory, texts: list[str], *, exists: bool) -> None
```

Add *texts*, least relevant first, so the most relevant ends up the newest; a new memory gets the description.
