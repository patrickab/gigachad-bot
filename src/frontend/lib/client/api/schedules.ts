// The user's scheduled tasks (`/api/scheduled-tasks`); typed by the backend's schema through `apiClient`.
import { apiClient, dataOf } from "../http/request"
import type { ScheduledTask, TaskDefinition, TaskRun } from "@/lib/domain/schedules"

const pathOf = (taskId: string) => ({ params: { path: { task_id: taskId } } })

export function fetchScheduledTasks(signal?: AbortSignal): Promise<ScheduledTask[]> {
  return dataOf(apiClient.GET("/api/scheduled-tasks", { signal }))
}

export function createScheduledTask(task: TaskDefinition): Promise<ScheduledTask> {
  return dataOf(apiClient.POST("/api/scheduled-tasks", { body: task }))
}

export function replaceScheduledTask(taskId: string, task: TaskDefinition): Promise<ScheduledTask> {
  return dataOf(apiClient.PUT("/api/scheduled-tasks/{task_id}", { ...pathOf(taskId), body: task }))
}

export function enableScheduledTask(taskId: string, enabled: boolean): Promise<ScheduledTask> {
  return dataOf(apiClient.PUT("/api/scheduled-tasks/{task_id}/enabled", { ...pathOf(taskId), body: { enabled } }))
}

export function runScheduledTask(taskId: string): Promise<ScheduledTask> {
  return dataOf(apiClient.POST("/api/scheduled-tasks/{task_id}/run", pathOf(taskId)))
}

export async function deleteScheduledTask(taskId: string): Promise<void> {
  await dataOf(apiClient.DELETE("/api/scheduled-tasks/{task_id}", pathOf(taskId)))
}

/** The task's last runs, newest first. */
export function fetchTaskRuns(taskId: string, signal?: AbortSignal): Promise<TaskRun[]> {
  return dataOf(apiClient.GET("/api/scheduled-tasks/{task_id}/runs", { ...pathOf(taskId), signal }))
}
