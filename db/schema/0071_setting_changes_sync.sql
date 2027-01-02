-- The change log also names the user settings that changed, so that open pages read them again.
-- Only widens what is allowed: a backend that records no settings goes on as before.
ALTER TABLE changes
    DROP CONSTRAINT changes_resource_kind_check,
    ADD CONSTRAINT changes_resource_kind_check
        CHECK (resource_kind IN ('document', 'asset', 'vault_root', 'setting'));
