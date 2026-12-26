"""The stored JSON codec: its format, and that what orjson refuses is still written and read."""

import math

import pytest

from lib.foundation.json_io import dump_json, load_json


@pytest.mark.parametrize(
    ("data", "stored"),
    [
        ({"b": "Grüße", "a": [1, 2.5, None]}, '{"b":"Grüße","a":[1,2.5,null]}'),
        ({"id": 2**70}, f'{{"id":{2**70}}}'),
        ({1: "ü"}, '{"1":"ü"}'),
        ([math.nan], "[null]"),
    ],
    ids=["compact", "integer beyond 64 bit", "non-string key", "NaN"],
)
def test_dump_writes_the_stored_format(data, stored):
    assert dump_json(data) == stored.encode()


@pytest.mark.parametrize(
    ("stored", "data"),
    [
        (b'{\n  "a": [\n    1\n  ]\n}\n', {"a": [1]}),
        (b'{"a":-Infinity}', {"a": -math.inf}),
        (rb'{"a":"\ud83d"}', {"a": "\ud83d"}),
        (b'\xef\xbb\xbf{"a":1}', {"a": 1}),
        (str(2**70).encode(), float(2**70)),
    ],
    ids=["old indent", "infinity", "escaped lone surrogate", "BOM", "integer beyond 64 bit"],
)
def test_load_reads_every_stored_document(stored, data):
    assert load_json(stored) == data


def test_load_reads_nan():
    assert math.isnan(load_json(b"[NaN]")[0])


@pytest.mark.parametrize("content", [b"", b'{"a":', b'"\xff"'], ids=["empty", "cut off", "not UTF-8"])
def test_malformed_content_raises_value_error(content):
    with pytest.raises(ValueError):
        load_json(content)


def test_text_that_cannot_be_encoded_raises_value_error():
    with pytest.raises(UnicodeEncodeError):
        dump_json({"a": "\ud83d"})
