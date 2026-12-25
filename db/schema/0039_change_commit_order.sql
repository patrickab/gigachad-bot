-- Number a user's changes in the order they become visible, so a device that reads on from the last `seq` it saw
-- misses nothing. The number an insert draws is provisional: a long transaction would commit it after a device had
-- already read a higher one. At commit, each row gets its final number and is announced with it.
--
-- The lock per user is held until the commit is visible, so the next transaction to number a change draws a higher one.
-- It is taken at commit, not at the insert: a transaction still waiting for other rows must not hold it, or it deadlocks
-- with one that locked those rows first. For the same reason a transaction records changes of one user only.
CREATE FUNCTION publish_change() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    published changes%ROWTYPE;
BEGIN
    PERFORM pg_advisory_xact_lock(hashtextextended('gigachad-changes:' || NEW.user_id, 0));

    UPDATE changes SET seq = nextval(pg_get_serial_sequence('changes', 'seq'))
    WHERE seq = NEW.seq
    RETURNING * INTO published;
    -- A later change of the same transaction superseded and pruned this one.
    IF NOT FOUND THEN
        RETURN NULL;
    END IF;

    PERFORM pg_notify(
        'gigachad_changes',
        json_build_object(
            'seq', published.seq,
            'user_id', published.user_id,
            'resource_kind', published.resource_kind,
            'resource_key', published.resource_key,
            'version', published.version,
            'operation', published.operation,
            'device_id', published.device_id,
            'moved_to', published.moved_to
        )::text
    );
    RETURN NULL;
END;
$$;

DROP TRIGGER changes_notify ON changes;
DROP FUNCTION notify_change();

CREATE CONSTRAINT TRIGGER changes_publish AFTER INSERT ON changes
    DEFERRABLE INITIALLY DEFERRED
    FOR EACH ROW EXECUTE FUNCTION publish_change();
