-- A weekly cron schedule that skips every other week (`lib/threads/scheduled_tasks.py`), which cron itself cannot say.
ALTER TABLE scheduled_tasks
    ADD COLUMN biweekly boolean NOT NULL DEFAULT false,
    ADD CHECK (NOT biweekly OR cron IS NOT NULL);
