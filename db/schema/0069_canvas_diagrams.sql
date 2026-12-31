-- Canvases hold diagram shapes and the connections between them.
ALTER TABLE canvas_mutations DROP CONSTRAINT canvas_mutations_entity_check;
ALTER TABLE canvas_mutations ADD CONSTRAINT canvas_mutations_entity_check
    CHECK (entity IN ('stroke', 'frame', 'attachment', 'text', 'shape', 'connection'));
