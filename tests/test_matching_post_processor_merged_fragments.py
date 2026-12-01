# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Component regressions for orphan text inside a merged table cell.

Each case runs the actual matching/postprocessing workflow once, using synthetic
predictions instead of model inference. These tests do not convert a PDF.
"""

import copy
import json
from pathlib import Path

import pytest

from docling_ibm_models.tableformer.data_management.matching_post_processor import (
    MatchingPostProcessor,
)


@pytest.fixture
def fragments():
    return json.loads(
        (
            Path(__file__).parent / "test_data" / "merged_orphan_fragments.json"
        ).read_text()
    )


def _process(case):
    return MatchingPostProcessor({"predict": {"pdf_cell_iou_thres": 0.2}}).process(
        copy.deepcopy(case)
    )


def _owner(result, token_id):
    matches = result["matches"][str(token_id)]
    assert len(matches) == 1
    return next(
        cell
        for cell in result["table_cells"]
        if cell["cell_id"] == matches[0]["table_cell_id"]
    )


def _assert_tokens_preserved(case, result):
    assert result["pdf_cells"] == case["pdf_cells"]
    assert set(result["matches"]) == {str(t["id"]) for t in case["pdf_cells"]}
    assert all(len(matches) == 1 for matches in result["matches"].values())


def _assert_no_grid_overlap(result):
    occupied = {}
    for cell in result["table_cells"]:
        for row in range(cell["row_id"], cell["row_id"] + cell.get("rowspan_val", 1)):
            for col in range(
                cell["column_id"], cell["column_id"] + cell.get("colspan_val", 1)
            ):
                assert (row, col) not in occupied, (occupied.get((row, col)), cell)
                occupied[row, col] = cell["cell_id"]


@pytest.mark.parametrize("layout", ["horizontal", "vertical"])
def test_merged_cell_recovers_its_fragments_without_new_grid_cells(fragments, layout):
    case = fragments[layout]
    merged = case["table_cells"][-1]
    orphan_ids = [
        t["id"] for t in case["pdf_cells"] if str(t["id"]) not in case["matches"]
    ]

    result = _process(case)

    for token_id in orphan_ids:
        owner = _owner(result, token_id)
        assert owner["cell_id"] == merged["cell_id"]
        for key in ["row_id", "column_id", "label", "rowspan_val", "colspan_val"]:
            assert owner.get(key) == merged.get(key)
        assert _owner(result, 3)["cell_id"] == owner["cell_id"]
    assert len(result["table_cells"]) == len(case["table_cells"])
    _assert_tokens_preserved(case, result)
    _assert_no_grid_overlap(result)


def test_horizontal_recovery_uses_individual_text_lines(fragments):
    case = fragments["horizontal"]
    # The second line overlaps the orphan on X, but not on Y. The first line
    # is aligned with the orphan and leaves room for it on its left.
    case["table_cells"][-1]["bbox"] = [44, 35, 75, 70]
    case["pdf_cells"][-1]["bbox"] = [40, 35, 43, 45]
    case["pdf_cells"].append({"id": 5, "text": "next line", "bbox": [40, 60, 75, 70]})
    case["matches"]["5"] = [{"table_cell_id": 3, "iopdf": 0.8}]

    result = _process(case)

    assert _owner(result, 4)["cell_id"] == _owner(result, 3)["cell_id"]
    assert _owner(result, 5)["cell_id"] == _owner(result, 3)["cell_id"]
    _assert_tokens_preserved(case, result)
    _assert_no_grid_overlap(result)


def test_horizontal_recovery_does_not_merge_colliding_pdf_text(fragments):
    case = fragments["horizontal"]
    # The predicted box is narrower than its matched text. The orphan
    # misses that prediction but collides with the original matched token.
    case["table_cells"][-1]["bbox"] = [55, 35, 75, 45]
    case["pdf_cells"][-1]["bbox"] = [40, 35, 51, 45]

    result = _process(case)

    assert _owner(result, 4)["cell_id"] != _owner(result, 3)["cell_id"]
    _assert_tokens_preserved(case, result)


@pytest.mark.parametrize("orphan_ids", [(4, 5), (5, 4)])
def test_colliding_orphans_both_keep_existing_recovery(fragments, orphan_ids):
    case = fragments["horizontal"]
    case["pdf_cells"][-1]["id"] = orphan_ids[0]
    case["pdf_cells"].append(
        {"id": orphan_ids[1], "text": "other orphan", "bbox": [41, 35, 46, 45]}
    )

    result = _process(case)

    first_owner = _owner(result, orphan_ids[0])
    second_owner = _owner(result, orphan_ids[1])
    assert first_owner["cell_id"] == second_owner["cell_id"]
    assert first_owner["cell_id"] != _owner(result, 3)["cell_id"]
    assert (first_owner["row_id"], first_owner["column_id"]) == (1, 1)
    _assert_tokens_preserved(case, result)


def test_recovery_does_not_cross_another_cells_text_on_the_same_line(fragments):
    case = fragments["horizontal"]
    case["table_cells"][-1]["bbox"] = [90, 35, 110, 45]
    case["pdf_cells"][3]["bbox"] = [90, 35, 110, 45]
    case["table_cells"].append(
        {
            "cell_id": 4,
            "row_id": 1,
            "column_id": 3,
            "bbox": [60, 35, 70, 45],
            "cell_class": 2,
            "label": "body",
        }
    )
    case["pdf_cells"].append({"id": 5, "text": "neighbor", "bbox": [60, 35, 70, 45]})
    case["matches"]["5"] = [{"table_cell_id": 4, "iopdf": 1.0}]

    result = _process(case)

    assert _owner(result, 4)["cell_id"] != _owner(result, 3)["cell_id"]
    assert _owner(result, 5)["cell_id"] == 4
    _assert_tokens_preserved(case, result)


def test_multiple_covering_cells_keep_the_existing_recovery(fragments):
    case = fragments["horizontal"]
    case["table_cells"].append(
        {
            "cell_id": 4,
            "row_id": 1,
            "column_id": 0,
            "bbox": [80, 35, 90, 45],
            "cell_class": 2,
            "label": "body",
            "colspan_val": 3,
        }
    )
    case["pdf_cells"].append(
        {"id": 5, "text": "other candidate", "bbox": [80, 35, 90, 45]}
    )
    case["matches"]["5"] = [{"table_cell_id": 4, "iopdf": 1.0}]

    result = _process(case)

    assert _owner(result, 4)["cell_id"] not in {3, 4}
    _assert_tokens_preserved(case, result)


def test_recovery_preserves_an_existing_exact_slot(fragments):
    case = fragments["horizontal"]
    case["table_cells"][-1]["colspan_val"] = 1
    case["table_cells"][-1]["column_id"] = 1

    result = _process(case)

    assert _owner(result, 4)["cell_id"] == _owner(result, 3)["cell_id"]
    _assert_tokens_preserved(case, result)


def test_unoccupied_slot_still_creates_a_cell(fragments):
    case = fragments["horizontal"]
    case["table_cells"][-1]["colspan_val"] = 1

    result = _process(case)

    owner = _owner(result, 4)
    assert owner["cell_id"] != _owner(result, 3)["cell_id"]
    assert (owner["row_id"], owner["column_id"]) == (1, 1)
    _assert_tokens_preserved(case, result)
    _assert_no_grid_overlap(result)


def test_vertical_recovery_allows_overlapping_font_bounds_on_separate_lines(fragments):
    case = fragments["vertical"]
    case["table_cells"][-1]["bbox"] = [40, 10, 60, 18]
    case["table_cells"][1]["bbox"] = [10, 25, 20, 35]
    case["pdf_cells"][1]["bbox"] = [10, 25, 20, 35]
    case["pdf_cells"][4]["bbox"] = [42, 19, 48, 29]
    case["pdf_cells"].pop()

    result = _process(case)

    assert _owner(result, 4)["cell_id"] == _owner(result, 3)["cell_id"]
    _assert_tokens_preserved(case, result)
    _assert_no_grid_overlap(result)


def test_rowspan_recovery_does_not_claim_a_different_physical_column(fragments):
    case = fragments["vertical"]
    case["pdf_cells"][4]["bbox"] = [70, 35, 80, 45]
    case["pdf_cells"].pop()

    result = _process(case)

    assert _owner(result, 4)["cell_id"] != _owner(result, 3)["cell_id"]
    _assert_tokens_preserved(case, result)


def test_equally_close_neighbor_makes_horizontal_ownership_ambiguous(fragments):
    case = fragments["horizontal"]
    case["table_cells"].append(
        {
            "cell_id": 4,
            "row_id": 1,
            "column_id": 3,
            "bbox": [15, 35, 35, 45],
            "cell_class": 2,
            "label": "body",
        }
    )
    case["pdf_cells"].append({"id": 5, "text": "neighbor", "bbox": [15, 35, 35, 45]})
    case["matches"]["5"] = [{"table_cell_id": 4, "iopdf": 1.0}]

    result = _process(case)

    assert _owner(result, 4)["cell_id"] != _owner(result, 3)["cell_id"]
    assert _owner(result, 5)["cell_id"] == 4
    _assert_tokens_preserved(case, result)


def test_recovery_leaves_a_token_already_assigned_to_another_cell(fragments):
    case = fragments["horizontal"]
    case["table_cells"].append(
        {
            "cell_id": 4,
            "row_id": 1,
            "column_id": 3,
            "bbox": [40, 35, 45, 45],
            "cell_class": 2,
            "label": "body",
        }
    )
    case["matches"]["4"] = [{"table_cell_id": 4, "iopdf": 1.0}]

    result = _process(case)

    assert _owner(result, 4)["cell_id"] == 4
    assert _owner(result, 3)["cell_id"] == 3
    _assert_tokens_preserved(case, result)
