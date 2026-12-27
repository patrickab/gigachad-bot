# `factory/preview_sample_plan.py`

Give a claimed app a small made-up factory plan of its sample repository, so that factory views show something.

## Directory

- [`factory/`](../factory.md)

## Imports

- [`src/lib/previews/preview_plans.py`](../src/lib/previews/preview_plans.py.md)

## Imported by

- [`factory/preview_seed.py`](preview_seed.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`add_sample_plan`](#interface-add_sample_plan) | function | ×1 | ×1 | Show a sample plan of the git repository *repository* in the app with the data folder *data_folder*. | `factory/preview_sample_plan.py:28-47` |
| [`FACTORY_CLI`](#interface-FACTORY_CLI) | constant | ×0 | ×0 |  | `factory/preview_sample_plan.py:23` |
| [`PLAN_NAME`](#interface-PLAN_NAME) | constant | ×0 | ×0 |  | `factory/preview_sample_plan.py:22` |
| [`RECORDS_SCRIPT`](#interface-RECORDS_SCRIPT) | constant | ×0 | ×0 |  | `factory/preview_sample_plan.py:24` |
| [`WHOLE_MACHINE`](#interface-WHOLE_MACHINE) | constant | ×0 | ×0 |  | `factory/preview_sample_plan.py:25` |

<a id="interface-add_sample_plan"></a>

**`add_sample_plan`** · `factory/preview_sample_plan.py:28-47` · function · ×1 files · ×1 uses

```python
def add_sample_plan(repository: Path, data_folder: Path, stores: Path) -> None
```

Show a sample plan of the git repository *repository* in the app with the data folder *data_folder*.

<a id="interface-FACTORY_CLI"></a>

**`FACTORY_CLI`** · `factory/preview_sample_plan.py:23` · constant · ×0 files · ×0 uses

```python
FACTORY_CLI
```

<a id="interface-PLAN_NAME"></a>

**`PLAN_NAME`** · `factory/preview_sample_plan.py:22` · constant · ×0 files · ×0 uses

```python
PLAN_NAME
```

<a id="interface-RECORDS_SCRIPT"></a>

**`RECORDS_SCRIPT`** · `factory/preview_sample_plan.py:24` · constant · ×0 files · ×0 uses

```python
RECORDS_SCRIPT
```

<a id="interface-WHOLE_MACHINE"></a>

**`WHOLE_MACHINE`** · `factory/preview_sample_plan.py:25` · constant · ×0 files · ×0 uses

```python
WHOLE_MACHINE
```
