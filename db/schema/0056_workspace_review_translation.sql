-- A review in plain language for the user (contract finding-translation).
ALTER TABLE workspace_reviews
    -- The git tree the review judged, null when unknown. Nothing keeps it alive in git.
    ADD COLUMN reviewed_tree text,
    -- The cheap model's answer as given, with the exact request and what the call took; null until one fits. It replaces
    -- `digest`, which only older rounds hold.
    ADD COLUMN translation jsonb;
