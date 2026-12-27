"""`/api/scheduled-tasks`: the user's scheduled tasks (`lib.threads.scheduled_tasks`) for their view. Host access only."""

import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from backend.http_plumbing import http_errors
from backend.identity import RequestIdentity, get_request_identity, host_access_only
from backend.routes.deps import FOREIGN_THREAD, get_pool, is_foreign_thread
from lib.model_access.genai_host import ContractModel
from lib.threads import task_scheduler
from lib.threads.scheduled_tasks import ScheduledTask, ScheduledTasks, TaskDefinition, TaskNotFound, TaskRefused, TaskRun, TaskRunning

router = APIRouter(prefix="/api/scheduled-tasks", tags=["scheduled-tasks"], dependencies=[host_access_only("scheduled tasks")])

REFUSALS = ((TaskNotFound, 404, None), (TaskRefused, 422, None), (TaskRunning, 409, None))


def get_scheduled_tasks(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> ScheduledTasks:
    return ScheduledTasks(get_pool(), identity.user_id)


Tasks = Annotated[ScheduledTasks, Depends(get_scheduled_tasks)]


class EnabledBody(ContractModel):
    enabled: bool


@router.get("")
def get_tasks(tasks: Tasks) -> list[ScheduledTask]:
    return tasks.listed()


@router.post("")
def post_task(body: TaskDefinition, tasks: Tasks) -> ScheduledTask:
    with http_errors(*REFUSALS):
        return tasks.create(body)


@router.put("/{task_id}")
def put_task(task_id: UUID, body: TaskDefinition, tasks: Tasks) -> ScheduledTask:
    """Replace what the task does. A paused task stays paused; a single run that is over starts anew with a new time."""
    with http_errors(*REFUSALS):
        return tasks.replace(task_id, body)


@router.put("/{task_id}/enabled")
def put_enabled(task_id: UUID, body: EnabledBody, tasks: Tasks) -> ScheduledTask:
    with http_errors(*REFUSALS):
        return tasks.set_enabled(task_id, enabled=body.enabled)


@router.delete("/{task_id}", status_code=204)
def delete_task(task_id: UUID, tasks: Tasks) -> None:
    with http_errors(*REFUSALS):
        tasks.delete(task_id)


@router.get("/{task_id}/runs")
def get_runs(task_id: UUID, tasks: Tasks) -> list[TaskRun]:
    with http_errors(*REFUSALS):
        return tasks.runs(task_id)


@router.post("/{task_id}/run")
async def post_run(task_id: UUID, tasks: Tasks) -> ScheduledTask:
    """Run the task now, beside its schedule."""
    with http_errors(*REFUSALS):
        task = await asyncio.to_thread(tasks.get, task_id)
        if task.thread_id is not None and is_foreign_thread(task.thread_id):
            raise HTTPException(status_code=409, detail=FOREIGN_THREAD)
        task_scheduler.begin(get_pool(), await asyncio.to_thread(tasks.claim_now, task_id), is_manual=True)
        return await asyncio.to_thread(tasks.get, task_id)
