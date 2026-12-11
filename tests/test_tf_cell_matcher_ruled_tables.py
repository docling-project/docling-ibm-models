# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

import cv2
import numpy as np
import pytest

from docling_ibm_models.tableformer.data_management.matching_post_processor import (
    MatchingPostProcessor,
)
from docling_ibm_models.tableformer.data_management.tf_cell_matcher import CellMatcher
from docling_ibm_models.tableformer.otsl import otsl_to_html


def _match_input(ruled: bool, scrambled: bool) -> tuple[dict, dict]:
    xs = [10, 70, 130, 180, 230]
    ys = [10, 40, 70, 100]
    image = np.full((110, 240, 3), 255, dtype=np.uint8)
    if ruled:
        for x in xs:
            cv2.line(image, (x, ys[0]), (x, ys[-1]), (0, 0, 0))
        for y in ys:
            cv2.line(image, (xs[0], y), (xs[-1], y), (0, 0, 0))
    row_text = [
        ("Country", "Charge", "Invoice Date", "Payment Due Date"),
        ("Brazil", "$100", "1/1", "2/1"),
        ("Brazil", "$200", "1/2", "2/2"),
    ]
    tokens, boxes = [], []
    for row, texts in enumerate(row_text):
        current = []
        for column, word in enumerate(texts):
            box = [xs[column] + 8, ys[row] + 8, xs[column] + 26, ys[row] + 17]
            bbox = dict(zip(("l", "t", "r", "b"), box))
            tokens.append({"text": word, "id": len(tokens), "bbox": bbox})
            current.append(
                [
                    (box[0] - 10) / 220,
                    (box[1] - 10) / 90,
                    (box[2] - 10) / 220,
                    (box[3] - 10) / 90,
                ]
            )
        if row and scrambled:
            current = current[1:] + current[:1]
        if row == 2 and scrambled:
            # The model emitted two invoice boxes and missed the due-date box.
            current[2] = current[1]
        boxes.extend(current)
    sequence = ["ched"] * 4 + ["nl"] + (["fcel"] * 4 + ["nl"]) * 2
    prediction = {
        "bboxes": boxes,
        "classes": [2] * len(boxes),
        "rs_seq": sequence,
        "html_seq": otsl_to_html(sequence, False),
    }
    page = {"image": image, "width": 240, "height": 110, "tokens": tokens}
    return page, prediction


def _word_owners(page: dict, prediction: dict) -> tuple[tuple[int, int], ...]:
    config = {"predict": {"pdf_cell_iou_thres": 0.05}}
    matcher = CellMatcher(config)
    match = matcher.match_cells(page, [10, 10, 230, 100], prediction)
    result = MatchingPostProcessor(config).process(match)
    cell_offsets = {
        cell["cell_id"]: (cell["row_id"], cell["column_id"])
        for cell in result["table_cells"]
    }
    return tuple(
        cell_offsets[result["matches"][str(token["id"])][0]["table_cell_id"]]
        for token in page["tokens"]
    )


@pytest.mark.parametrize(
    ("ruled", "scrambled"),
    [
        (True, True),
        (True, False),
        (False, True),
    ],
    ids=["repair-ruled-table", "aligned-table", "repair-borderless-table"],
)
def test_matches_words_to_the_physical_columns(ruled: bool, scrambled: bool) -> None:
    page, prediction = _match_input(ruled, scrambled)
    assert _word_owners(page, prediction) == tuple(divmod(i, 4) for i in range(12))


def test_drawn_rows_recover_a_header_word_across_the_inferred_row_boundary() -> None:
    page, prediction = _match_input(ruled=True, scrambled=True)
    # This word fits in the drawn header row, which ends at y=40. Its box
    # crosses the inferred boundary between the predicted text boxes.
    page["tokens"].append(
        {"id": 12, "text": "(note)", "bbox": {"l": 78, "t": 36, "r": 96, "b": 39}}
    )
    assert _word_owners(page, prediction) == (
        *tuple(divmod(i, 4) for i in range(12)),
        (0, 1),
    )


def test_model_only_boxes_follow_physical_columns() -> None:
    config = {"predict": {"pdf_cell_iou_thres": 0.05}}
    matcher = CellMatcher(config)
    page, prediction = _match_input(ruled=False, scrambled=True)
    page.pop("image")
    match = matcher.match_cells_dummy(page, [10, 10, 230, 100], prediction)

    assert match["matches"] == {}
    for token in page["tokens"]:
        word = token["bbox"]
        x = (word["l"] + word["r"]) / 2
        y = (word["t"] + word["b"]) / 2
        owners = [
            (cell["row_id"], cell["column_id"])
            for cell in match["table_cells"]
            if cell["bbox"][0] <= x < cell["bbox"][2]
            and cell["bbox"][1] <= y < cell["bbox"][3]
        ]
        assert owners == [divmod(token["id"], 4)]


def test_preserves_unambiguous_word_groups_when_repairing_columns() -> None:
    page, prediction = _match_input(ruled=False, scrambled=True)
    # Restore a distinct due-date box and extend the word group in the
    # last predicted box, which physically sits in the first column.
    due = page["tokens"][11]["bbox"]
    prediction["bboxes"][10] = [
        (due["l"] - 10) / 220,
        (due["t"] - 10) / 90,
        (due["r"] - 10) / 220,
        (due["b"] - 10) / 90,
    ]
    prediction["bboxes"][11][2] = (66 - 10) / 220
    page["tokens"].append(
        {"id": 12, "text": "suffix", "bbox": {"l": 58, "t": 78, "r": 66, "b": 87}}
    )
    assert _word_owners(page, prediction) == (
        *tuple(divmod(i, 4) for i in range(12)),
        (2, 0),
    )


def test_ordered_table_retains_predicted_boxes() -> None:
    config = {"predict": {"pdf_cell_iou_thres": 0.05}}
    matcher = CellMatcher(config)
    page, prediction = _match_input(ruled=True, scrambled=False)
    match = matcher.match_cells_dummy(page, [10, 10, 230, 100], prediction)

    assert match["table_cells"][0]["bbox"] == pytest.approx([18, 18, 36, 27])
