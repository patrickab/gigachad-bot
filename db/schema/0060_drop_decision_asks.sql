-- Nothing asks the owner through `decision_asks` anymore. A table that still holds questions stays, so none is lost.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM decision_asks) THEN
        DROP TABLE decision_asks;
    END IF;
END
$$;
