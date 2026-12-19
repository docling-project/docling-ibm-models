# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Postprocessing regressions with synthetic predictions, without model inference."""

import copy
import json
from pathlib import Path

import pytest

from docling_ibm_models.tableformer.data_management.matching_post_processor import (
    MatchingPostProcessor,
)


@pytest.fixture
def no_median_case():
    return json.loads(
        (Path(__file__).parent / "test_data" / "no_median_alignment.json").read_text()
    )


def _process(case):
    return MatchingPostProcessor(case["config"]).process(copy.deepcopy(case["input"]))


def _owner(result, token_id):
    matches = result["matches"][str(token_id)]
    assert len(matches) == 1
    return next(
        c for c in result["table_cells"] if c["cell_id"] == matches[0]["table_cell_id"]
    )


def _assert_complete_unique_assignment(case, result):
    assert result["pdf_cells"] == case["input"]["pdf_cells"]
    assert set(result["matches"]) == {str(t["id"]) for t in result["pdf_cells"]}
    assert all(len(matches) == 1 for matches in result["matches"].values())
    occupied = {}
    for cell in result["table_cells"]:
        for row in range(cell["row_id"], cell["row_id"] + cell.get("rowspan_val", 1)):
            for col in range(
                cell["column_id"], cell["column_id"] + cell.get("colspan_val", 1)
            ):
                assert (row, col) not in occupied, (occupied.get((row, col)), cell)
                occupied[row, col] = cell["cell_id"]


@pytest.mark.parametrize("excluded_span", ["rowspan_val", "colspan_val"])
def test_no_sample_keeps_matched_class_one_in_its_merged_cell(
    no_median_case, excluded_span
):
    # The header is a good match but its span metadata excludes it from medians.
    header = no_median_case["input"]["table_cells"][1]
    header.pop("colspan_val")
    header[excluded_span] = 1
    merged = no_median_case["input"]["table_cells"][2]
    merged["source_annotation"] = "keep synthetic metadata"

    result = _process(no_median_case)

    for token_id, expected in no_median_case["expected_owners"].items():
        actual = _owner(result, token_id)
        assert {key: actual.get(key) for key in expected} == expected
    assert _owner(result, 2)["cell_id"] == _owner(result, 3)["cell_id"]
    actual = _owner(result, 2)
    assert actual["cell_class"] == 1
    assert actual["label"] == merged["label"]
    assert actual["source_annotation"] == merged["source_annotation"]
    # The normal final alignment still fits the box to the matched PDF tokens.
    assert actual["bbox"] == [115, 32, 180, 65]
    assert len(result["table_cells"]) == len(no_median_case["input"]["table_cells"])
    _assert_complete_unique_assignment(no_median_case, result)


def test_column_with_no_good_cells_keeps_existing_text_ownership(no_median_case):
    no_median_case["input"]["table_cells"][1]["cell_class"] = 1

    result = _process(no_median_case)

    for token_id, expected in no_median_case["expected_owners"].items():
        actual = _owner(result, token_id)
        assert {key: actual.get(key) for key in expected} == expected
    _assert_complete_unique_assignment(no_median_case, result)


def test_unmatched_empty_cell_does_not_acquire_neighbor_text(no_median_case):
    empty_id = 6
    no_median_case["input"]["table_cells"].append(
        {
            "cell_id": empty_id,
            "row_id": 3,
            "column_id": 1,
            "cell_class": 1,
            "label": "body",
            "bbox": [110, 80, 190, 95],
        }
    )

    result = _process(no_median_case)

    assert all(
        m["table_cell_id"] != empty_id
        for matches in result["matches"].values()
        for m in matches
    )
    _assert_complete_unique_assignment(no_median_case, result)


def test_horizontal_span_with_no_samples_keeps_both_text_tokens(no_median_case):
    case = no_median_case
    merged = case["input"]["table_cells"][2]
    merged.pop("rowspan_val")
    merged["colspan_val"] = 2
    merged["bbox"] = [110, 30, 260, 45]
    # Replace the neighboring cell by the horizontal merged cell's second token.
    case["input"]["table_cells"] = [
        c for c in case["input"]["table_cells"] if c["cell_id"] != 4
    ]
    case["input"]["pdf_cells"] = [t for t in case["input"]["pdf_cells"] if t["id"] != 5]
    case["input"]["matches"].pop("5")
    case["input"]["pdf_cells"][3]["bbox"] = [215, 32, 255, 42]

    result = _process(case)

    assert _owner(result, 2)["cell_id"] == _owner(result, 3)["cell_id"]
    assert _owner(result, 2)["column_id"] == 1
    assert _owner(result, 2)["row_id"] == 1
    assert _owner(result, 2)["colspan_val"] == 2
    _assert_complete_unique_assignment(case, result)


@pytest.mark.parametrize(
    "sample_x_bounds,corrected_x_bounds",
    [
        pytest.param([(100, 120), (100, 140), (100, 160)], (100, 140), id="left"),
        pytest.param([(80, 120), (70, 130), (60, 140)], (80, 120), id="middle"),
        pytest.param([(80, 150), (100, 150), (120, 150)], (110, 150), id="right"),
        pytest.param([(0, 20), (0, 30), (0, 40)], (0, 40), id="valid-zero"),
    ],
)
def test_valid_samples_still_move_an_unmatched_cell(
    sample_x_bounds, corrected_x_bounds
):
    cells = [
        {
            "cell_id": row,
            "row_id": row,
            "column_id": 0,
            "cell_class": 2,
            "label": "body",
            "bbox": [left, row * 20, right, row * 20 + 10],
        }
        for row, (left, right) in enumerate(sample_x_bounds)
    ]
    tokens = [
        {"id": c["cell_id"], "text": f"sample {c['row_id']}", "bbox": c["bbox"][:]}
        for c in cells
    ]
    # This predicted box does not touch its text until the median correction.
    cells.append(
        {
            "cell_id": 3,
            "row_id": 3,
            "column_id": 0,
            "cell_class": 2,
            "label": "body",
            "bbox": [500, 60, 540, 70],
        }
    )
    left, right = corrected_x_bounds
    tokens.append({"id": 3, "text": "corrected", "bbox": [left, 60, right, 70]})
    case = {
        "config": {"predict": {"pdf_cell_iou_thres": 0.2}},
        "input": {
            "table_cells": cells,
            "pdf_cells": tokens,
            "matches": {
                str(row): [{"table_cell_id": row, "iopdf": 1.0}] for row in range(3)
            },
        },
    }

    result = _process(case)

    corrected = _owner(result, 3)
    assert corrected["cell_id"] == 3
    assert corrected["row_id"] == 3
    assert corrected["bbox"] == [left, 60, right, 70]
    _assert_complete_unique_assignment(case, result)


@pytest.mark.parametrize(
    "alignment,rescale,expected",
    [
        ("left", False, [100, 30, 140, 40]),
        ("left", True, [100, 30, 160, 50]),
        ("middle", False, [80, 30, 120, 40]),
        ("middle", True, [70, 30, 130, 50]),
        ("right", False, [60, 30, 100, 40]),
        ("right", True, [40, 30, 100, 50]),
    ],
)
def test_supported_rescaling_and_alignment_keep_their_geometry(
    alignment, rescale, expected
):
    cell = {
        "cell_id": 7,
        "row_id": 2,
        "column_id": 1,
        "cell_class": 2,
        "label": "body",
        "rowspan_val": 2,
        "bbox": [500, 30, 540, 40],
    }
    processor = MatchingPostProcessor({"predict": {"pdf_cell_iou_thres": 0.2}})

    actual = processor._move_cells_to_left_pos([cell], 100, rescale, 60, 20, alignment)

    assert actual == [{**cell, "bbox": expected}]
