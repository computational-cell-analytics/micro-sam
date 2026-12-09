import pytest
import numpy as np

from napari.layers import Labels

from micro_sam.sam_annotator.util import parse_label_ids, remove_label_ids


def test_parse_label_ids():
    assert parse_label_ids("3, 7 12-14,7") == [3, 7, 12, 13, 14]
    assert parse_label_ids("0, 2") == [2]
    assert parse_label_ids("  ") == []
    for text in ("a", "3-", "-3", "5-2", "1.5"):
        with pytest.raises(ValueError):
            parse_label_ids(text)


def test_remove_label_ids_with_undo():
    # Object 2 has stray fragments in other slices, which a contiguous fill would miss.
    data = np.zeros((3, 8, 8), dtype="uint32")
    data[0, :4, :4] = 1
    data[0, 5:, 5:] = 2
    data[1, 0, 7] = 2
    data[2, 7, 0] = 2
    data[2, 2:4, 2:4] = 3
    expected = data.copy()
    layer = Labels(data.copy())

    removed = remove_label_ids(layer, [2, 3, 9])
    np.testing.assert_array_equal(removed, [2, 3])
    assert set(np.unique(layer.data)) == {0, 1}

    layer.undo()
    np.testing.assert_array_equal(layer.data, expected)

    assert remove_label_ids(layer, [9]).size == 0
    np.testing.assert_array_equal(layer.data, expected)
