import json

import pytest

from gae_wam.utils.atomic_io import atomic_json_dump


def test_atomic_json_dump_publishes_complete_document(tmp_path):
    output = tmp_path / "result.json"

    atomic_json_dump(output, {"episodes": [1, 2]}, indent=2)

    assert json.loads(output.read_text(encoding="utf-8")) == {
        "episodes": [1, 2]
    }
    assert not list(tmp_path.glob(".result.json.*.tmp"))


def test_atomic_json_dump_preserves_previous_result_on_encoder_failure(
    tmp_path,
):
    output = tmp_path / "result.json"
    output.write_text('{"state": "complete"}\n', encoding="utf-8")

    with pytest.raises(TypeError):
        atomic_json_dump(output, {"bad": object()})

    assert json.loads(output.read_text(encoding="utf-8")) == {
        "state": "complete"
    }
    assert not list(tmp_path.glob(".result.json.*.tmp"))
