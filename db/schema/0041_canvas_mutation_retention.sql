-- The canvas store removes old rows of its mutation log. Only rows logged from
-- this step on may go: the rows that exist now are marked to stay.
ALTER TABLE canvas_mutations ADD COLUMN is_prunable boolean NOT NULL DEFAULT false;
ALTER TABLE canvas_mutations ALTER COLUMN is_prunable SET DEFAULT true;
CREATE INDEX canvas_mutations_prune_idx ON canvas_mutations (user_id, canvas_key, created_at) WHERE is_prunable;
