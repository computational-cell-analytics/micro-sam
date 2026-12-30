import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

import pytest

from micro_sam.v2.postprocessing import multicut_segmentation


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


def _volume_with_two_objects():
    labels = np.zeros((4, 32, 32), dtype="uint32")
    labels[:, 2:10, 2:10] = 1
    labels[:, 2:10, 14:22] = 2
    return labels


def test_cremi_metrics_ignore_label_zero():
    labels = np.zeros((4, 8, 8), dtype="uint32")
    labels[:, :4, :4], labels[:, :4, 4:] = 1, 2
    seg = np.zeros_like(labels)
    seg[:, :4] = 1  # Merges the two objects.
    metrics = common.cremi_metrics(seg, labels)
    assert metrics["vi_merge"] == pytest.approx(1.0)
    assert metrics["vi_split"] == pytest.approx(0.0)
    assert metrics["ignored_fraction"] == pytest.approx(0.5)

    seg[:, 4:] = np.arange(2, 34).reshape(1, 4, 8)
    assert common.cremi_metrics(seg, labels) == pytest.approx(metrics)


@pytest.mark.parametrize("boundary_weight", [0, 0.25])
def test_dense_search_scores_the_segmentation_of_the_library(monkeypatch, boundary_weight):
    rng = np.random.default_rng(0)
    prediction = rng.random((5, 4, 48, 48)).astype("float32")
    prediction[1:4] = rng.uniform(-1, 1, (3, 4, 48, 48))
    oversegmentation = {
        "density_threshold": 2.0, "sigma": 0.5, "n_iter": 25, "dt": 0.5, "boundary_weight": boundary_weight,
    }
    params_list = [
        {**oversegmentation, "beta": beta, "min_size": min_size} for beta in (0.4, 0.6) for min_size in (0, 20, 100)
    ]
    # The scores are the segmentations here.
    monkeypatch.setattr(parameter_search, "compute_metrics", lambda seg, *args: seg)
    segmentations = parameter_search.score_image_dense_cached(prediction, None, params_list)
    for params, seg in zip(params_list, segmentations):
        expected = multicut_segmentation(prediction, model_type="hvit_t_cells", verbose=False, **params)
        n_objects = len(np.unique(expected))
        assert len(np.unique(seg)) == n_objects
        assert len(np.unique(np.stack([seg.ravel(), expected.ravel()]), axis=1).T) == n_objects
    assert len(np.unique(segmentations[0])) > len(np.unique(segmentations[1])) > 1


@pytest.mark.parametrize("dataset_name, function, expected", [
    (sorted(common.DATASETS_DENSE)[0], "multicut_segmentation", {"boundary_weight": 0}),
    ("livecell", "flow_instance_segmentation", {"boundary_weight": 0, "boundary_mask_threshold": None}),
])
def test_postprocess_ais_applies_the_params_as_the_search_scored_them(monkeypatch, dataset_name, function, expected):
    calls = []
    monkeypatch.setattr(f"micro_sam.v2.postprocessing.{function}", lambda out, **kwargs: calls.append(kwargs))
    for params in ({"sigma": 0.5}, {"sigma": 0.5, "boundary_weight": 0.25}, None):
        common.postprocess_ais(None, dataset_name, "hvit_t_cells", params)
    assert expected.items() <= calls[0].items()
    assert calls[1]["boundary_weight"] == 0.25
    assert "boundary_weight" not in calls[2]


def test_min_size_combos_sweep_beta_for_dense_only():
    winner = {"beta": 0.4, "min_size": 100}
    combos = parameter_search.min_size_combos(winner, "dense", [winner, {"beta": 0.5, "min_size": 100}])
    assert len(combos) == 2 * len(parameter_search.MIN_SIZE_VALUES["dense"]) - 1
    assert winner not in combos and {"beta": 0.5, "min_size": 0} in combos

    winner = {"sigma": 0.5, "min_size": 50}
    combos = parameter_search.min_size_combos(winner, "2d", [winner])
    assert [params["min_size"] for params in combos] == [0, 5, 10, 25, 100, 200, 500, 1000]


def test_exclude_slivers_drops_small_cut_objects_only():
    labels = np.zeros((8, 32, 32), dtype="uint32")
    labels[2:6, :8, 2:10] = 1  # Cut by a face, but large.
    labels[3, 20:22, 20:22] = 2  # Small, but whole.
    labels[0, 2:6, 20:24] = 3  # A sliver.
    seg = labels.copy()
    seg[0, 2:6, 20:28] = 4  # Covers the sliver and 16 voxels next to it.
    seg[7, 20:24, 2:6] = 5  # A predicted sliver on the opposite face.

    gt, out, n_slivers = common.exclude_slivers(labels, seg, common.find_slivers(labels, min_size=20))
    expected = np.where(labels == 3, 0, labels)
    assert n_slivers == 1
    np.testing.assert_array_equal(gt, expected)
    np.testing.assert_array_equal(out, expected)


def test_compute_metrics_scores_inside_the_annotated_region_only():
    labels = _volume_with_two_objects()
    valid_roi = np.ones(labels.shape, dtype="bool")
    valid_roi[:, 24:] = False
    seg = labels.copy()
    seg[:, 26:30, 26:30] = 3
    assert parameter_search.compute_metrics(seg, labels, "sparse")["msa"] == pytest.approx(2 / 3)
    assert parameter_search.compute_metrics(seg, labels, "sparse", valid_roi=valid_roi)["msa"] == pytest.approx(1.0)


def test_compute_metrics_scores_a_perfect_and_a_wrong_segmentation():
    labels = _volume_with_two_objects()
    perfect = parameter_search.compute_metrics(labels.copy(), labels, "sparse")
    assert perfect == pytest.approx({"msa": 1.0, "sa50": 1.0, "sbd": 1.0})

    shrunk = labels.copy()
    shrunk[:, 7:10, 14:22] = 0  # An IoU of 0.625, a match at 3 of the 10 thresholds.
    metrics = parameter_search.compute_metrics(shrunk, labels, "sparse")
    assert metrics["sa50"] == pytest.approx(1.0)
    assert metrics["msa"] == pytest.approx((3 + 7 / 3) / 10)

    missed = np.where(labels == 2, 0, labels)
    metrics = parameter_search.compute_metrics(missed, labels, "sparse")
    assert metrics["msa"] == pytest.approx(0.5)
    assert metrics["sa50"] == pytest.approx(0.5)
    assert metrics["sbd"] < 1.0
