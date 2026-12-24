import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

import pytest


EVALUATION_ROOT = Path(__file__).parents[1] / "finetuning/v2/evaluation"
sys.path.insert(0, str(EVALUATION_ROOT))

import common  # noqa
import parameter_search  # noqa

SLIVER_DATASET = sorted(common.SLIVER_DATASETS)[0]
GRID = {"candidate_threshold": [1.0], "propagation_waves": [1, 4]}


def _write_sweep(path, **columns):
    row = {"candidate_threshold": 1.0, "propagation_waves": 1, "msa_mean": 0.8, "msa_std": 0.0, **columns}
    pd.DataFrame([row]).to_csv(path, index=False)


def test_parameter_search_recomputes_a_cache_that_lacks_a_grid_column(tmp_path, monkeypatch, capsys):
    output_dir = tmp_path / "hvit_t"
    output_dir.mkdir()
    pd.DataFrame([{"candidate_threshold": 1.0, "msa_mean": 0.8, "msa_std": 0.0}]).to_csv(
        output_dir / "sample.csv", index=False
    )
    config = {
        "criterion": "msa", "crop": None, "grid": GRID, "metric_mode": "msa", "mode": "apg", "ndim": 3,
        "spacing": None, "z_range": None, "scoring_marker": None,
    }
    monkeypatch.setattr(parameter_search, "has_val_split", lambda dataset_name: True)
    monkeypatch.setattr(parameter_search, "tuning_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(
        parameter_search, "n_samples", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("recompute")),
    )

    with pytest.raises(RuntimeError, match="recompute"):
        parameter_search.tune_parameters(
            model=None, mode="apg", dataset_name="sample", data_root="data", model_type="hvit_t",
            output_root=str(tmp_path), device="cpu",
        )

    assert "lacks parameter columns: ['propagation_waves']" in capsys.readouterr().out


def test_sweep_cache_accepts_a_sweep_with_the_current_grid_metric_and_scoring(tmp_path):
    csv_path = tmp_path / "sample.csv"
    _write_sweep(csv_path, gt_slivers_mean=0.0)
    config = {"grid": GRID, "criterion": "msa", "scoring_marker": "gt_slivers"}
    assert parameter_search.sweep_cache_is_current(csv_path, config)


def test_sweep_cache_rejects_a_sweep_that_was_scored_the_old_way(tmp_path, capsys):
    csv_path = tmp_path / "sample.csv"
    _write_sweep(csv_path)
    config = {"grid": GRID, "criterion": "msa", "scoring_marker": "gt_slivers"}
    assert not parameter_search.sweep_cache_is_current(csv_path, config)
    assert "lacks 'gt_slivers'" in capsys.readouterr().out


def test_sweep_cache_rejects_a_sweep_without_the_ranking_metric(tmp_path, capsys):
    csv_path = tmp_path / "sample.csv"
    _write_sweep(csv_path)
    config = {"grid": GRID, "criterion": "sa50", "scoring_marker": None}
    assert not parameter_search.sweep_cache_is_current(csv_path, config)
    assert "lacks the ranking metric 'sa50'" in capsys.readouterr().out


def test_sweep_has_params_compares_the_stored_combinations(tmp_path):
    csv_path = str(tmp_path / "sample.csv")
    params_list = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    assert not parameter_search.sweep_has_params(csv_path, params_list)

    np.savez_compressed(parameter_search.per_image_path(csv_path), params=json.dumps(params_list))
    assert parameter_search.sweep_has_params(csv_path, [{"b": 4, "a": 3}, {"b": 2, "a": 1}])
    assert not parameter_search.sweep_has_params(csv_path, params_list[:1])


def test_has_scored_objects_ignores_slivers():
    labels = np.zeros((4, 8, 8), dtype="uint32")
    labels[0, 0, 0] = 1  # A sliver: it touches a face and is small.
    assert common.has_scored_objects(labels)
    assert not common.has_scored_objects(labels, common.find_slivers(labels, min_size=10))

    labels[1:3, 3:5, 3:5] = 2  # A whole object inside the volume.
    assert common.has_scored_objects(labels, common.find_slivers(labels, min_size=10))


def test_has_scored_objects_handles_a_volume_that_is_all_sliver():
    labels = np.ones((2, 4, 4), dtype="uint32")
    slivers = common.find_slivers(labels, min_size=100)
    assert slivers[1].all()
    assert not common.has_scored_objects(labels, slivers)


def test_result_is_current_checks_the_scoring_marker(tmp_path):
    path = tmp_path / "result.csv"
    assert not common.result_is_current(path, SLIVER_DATASET)

    pd.DataFrame([{"msa": 0.5}]).to_csv(path, index=False)
    assert common.result_is_current(path, "livecell")
    assert not common.result_is_current(path, SLIVER_DATASET)

    pd.DataFrame([{"msa": 0.5, "gt_slivers": 0}]).to_csv(path, index=False)
    assert common.result_is_current(path, SLIVER_DATASET)
