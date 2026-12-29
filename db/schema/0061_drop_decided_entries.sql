-- Agents no longer record decisions through `decided_entries`. A table that still holds some stays, so none is lost.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM decided_entries) THEN
        DROP TABLE decided_entries;
    END IF;
END
$$;
