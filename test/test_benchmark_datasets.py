import hashlib
from itertools import combinations

import pytest

from micro_sam.v1.evaluation import benchmark_datasets as benchmark

pytestmark = pytest.mark.v1

categories = ("data", "crops", "automatic", "interactive")
retention_options = [None] + [list(group) for n in range(1, 5) for group in combinations(categories, n)]


@pytest.mark.parametrize("retain", retention_options)
@pytest.mark.parametrize("layout", ["shared", "default", "separate", "nested"])
def test_cleanup(tmp_path, monkeypatch, retain, layout):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "livecell"
    outputs = {"shared": tmp_path, "default": None, "separate": tmp_path / "out", "nested": folder / "raw/out"}
    output = outputs[layout]
    target = (output or tmp_path) / "livecell"
    caches = {
        "data": folder / "raw",
        "crops": folder / "roi_2d",
        "automatic": target / "amg_2d",
        "interactive": target / "interactive_segmentation_2d",
    }
    protected = [folder / "notes.txt", folder / "original/data.tif"]
    if layout != "nested":
        protected.extend([folder / "roi_3d/notes.txt", target / "ais_3d/notes.txt", target / "amg_notes/file.txt"])
    for path in protected:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name)
    results = target / "results/scores.csv"

    def download(**kwargs):
        caches["data"].mkdir(exist_ok=True)

    def extract(**kwargs):
        caches["crops"].mkdir(exist_ok=True)
        return 2

    def evaluate(**kwargs):
        caches["automatic"].mkdir(exist_ok=True)
        caches["interactive"].mkdir(exist_ok=True)
        if not results.exists():
            results.write_text("score\n0.75\n", newline="\n")

    monkeypatch.setattr(benchmark.datasets.livecell, "get_livecell_data", download)
    monkeypatch.setattr(benchmark, "_extract_slices_from_dataset", extract)
    monkeypatch.setattr(benchmark, "_run_benchmark_evaluation_series", evaluate)
    hashes = {results: hashlib.sha256(b"score\n0.75\n").digest()}
    hashes.update({path: hashlib.sha256(path.read_bytes()).digest() for path in protected})
    for _ in range(2):
        benchmark.run_benchmark_evaluations(tmp_path, "livecell", output_folder=output, retain=retain)
        for path, digest in hashes.items():
            assert hashlib.sha256(path.read_bytes()).digest() == digest
        for category, cache in caches.items():
            keep = category in (retain or []) or (layout == "nested" and category == "data")
            assert cache.exists() == keep
