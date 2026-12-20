-- Per-user settings (`lib/user_settings.py`): only the settings the user changed, keyed by setting name; the frontend owns the defaults.
ALTER TABLE users ADD COLUMN settings jsonb NOT NULL DEFAULT '{}'::jsonb;
UPDATE users SET settings = jsonb_build_object('animated_background', false) WHERE NOT animated_background;
ALTER TABLE users DROP COLUMN animated_background;
