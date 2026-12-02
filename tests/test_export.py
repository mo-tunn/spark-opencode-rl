"""Exercise local export gates without loading Spark weights or test tasks."""

import json
import runpy
from pathlib import Path

import pytest

from spark_opencode_rl.model import REVISION


export = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/export-bf16.py"))


def test_merge_probes_reject_nonfinite_scores_and_changed_tensors():
    compare = export["compare_rows"]
    measured = compare([[-1.0, -3.0], [-2.0]], [[-1.01, -3.03], [-2.0]])
    assert measured == {"tokens": 3, "mae": pytest.approx(.04 / 3), "max_error": pytest.approx(.03)}
    with pytest.raises(ValueError, match="nonfinite"):
        compare([[-1.0]], [[float("nan")]])
    with pytest.raises(ValueError):
        compare([[-1.0, -3.0]], [[-1.0]])


def test_export_requires_measured_pairs_and_modal_teardown(tmp_path):
    status = {"training": {"run_id": "train-fixture"},
              "paired": {"run_id": "eval-fixture", "paired_n": 0, "stage_state": "finished",
                         "bf16_adapter_sha256": "dummy"},
              "checkpoint": {"checkpoint_path": "train-fixture/checkpoints/00001-00000",
                             "base_revision": REVISION, "bf16_adapter_sha256": "dummy",
                             "producer_stage": "train", "separate_process_reload": True},
              "main_modal_resources_closed": True}
    source = tmp_path / "result.json"
    source.write_text(json.dumps(status))
    with pytest.raises(ValueError, match="paired BF16"):
        export["require_completed_comparison"](source, tmp_path)
    status["paired"]["paired_n"] = 1
    status["main_modal_resources_closed"] = False
    source.write_text(json.dumps(status))
    with pytest.raises(ValueError, match="teardown"):
        export["require_completed_comparison"](source, tmp_path)
