-- Drop the retired keys from the stored default models: the settings sync refuses a file that holds any but the current ones.
-- `updated_at` stays, because the sync dates the user's choice by it and a newer date would beat a real choice made elsewhere.
WITH stored AS MATERIALIZED (
    SELECT user_id, key, convert_from(content, 'UTF8') AS yaml
      FROM documents
     WHERE key = 'model/model-defaults.yaml' AND NOT is_dir
), converted AS (
    SELECT user_id, key, yaml,
           -- A long value continues on indented lines
           regexp_replace(
               yaml,
               '^(default_model|sandbox_model|omp_model|memory_model):[^\n]*(\n[ \t][^\n]*)*(\n|$)',
               '',
               'gn'
           ) AS current_yaml
      FROM stored
)
UPDATE documents
   SET content = convert_to(converted.current_yaml, 'UTF8'),
       version = documents.version + 1
  FROM converted
 WHERE documents.user_id = converted.user_id
   AND documents.key = converted.key
   AND converted.current_yaml <> converted.yaml;
