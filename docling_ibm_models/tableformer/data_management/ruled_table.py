# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Use a ruled table's physical cell bounds when the model scrambles a row."""

from bisect import bisect_right
from collections import defaultdict

import cv2
import numpy as np


def _rule_positions(mask: np.ndarray, axis: int) -> list[int]:
    coverage = np.count_nonzero(mask, axis=axis)
    hits = np.flatnonzero(coverage >= 0.75 * mask.shape[axis])
    runs = np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
    return [int((run[0] + run[-1]) // 2) for run in runs if run.size]


def align_cells_to_rulings(
    cells: list[dict],
    image: np.ndarray | None,
    table_bbox: list[float],
    pdf_cells: list[dict],
) -> list[dict]:
    """Recover box geometry before word matching, using a verified ruled grid.

    Require both an ordered line of cells and a clear inversion elsewhere.
    The printed row and column counts and the cell spans must agree with the
    prediction. An empty predicted span can cover an extra printed divider
    if there are no PDF words in that span.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim not in (2, 3)
        or image.dtype != np.uint8
        or not cells
        or not pdf_cells
    ):
        return cells

    by_row: dict[int, list[dict]] = defaultdict(list)
    for cell in cells:
        if cell.get("rowspan_val", 1) != 1:
            return cells
        by_row[cell["row_id"]].append(cell)
    row_count = len(by_row)
    if max(by_row) != row_count - 1:
        return cells

    ordered = inverted = False
    for row in by_row.values():
        boxes = [
            cell["bbox"]
            for cell in sorted(row, key=lambda cell: cell["column_id"])
            if cell["label"] != "ecel"
            and cell.get("colspan_val", 1) == 1
            and cell["bbox"][0] < cell["bbox"][2]
        ]
        if len(boxes) > 1:
            ordered |= all(a[0] < b[0] for a, b in zip(boxes, boxes[1:]))
            inverted |= any(a[0] >= b[2] for a, b in zip(boxes, boxes[1:]))
    if not (ordered and inverted):
        return cells

    left, top, right, bottom = (round(v) for v in table_bbox)
    padding = 8
    x_origin, y_origin = max(0, left - padding), max(0, top - padding)
    crop = image[y_origin : bottom + padding, x_origin : right + padding]
    height, width = crop.shape[:2]
    if min(height, width) < 24 or max(height, width) > 4096:
        return cells
    if crop.ndim == 2:
        gray = crop
    elif crop.ndim == 3 and crop.shape[2] in (3, 4):
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    else:
        return cells
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    vertical = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((height // 3, 1), np.uint8)
    )
    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((1, width // 3), np.uint8)
    )
    xs, ys = _rule_positions(vertical, 0), _rule_positions(horizontal, 1)
    column_count = max(c["column_id"] + c.get("colspan_val", 1) for c in cells)
    if len(xs) != column_count + 1 or len(ys) != row_count + 1:
        return cells
    for observed, expected in zip(
        (xs[0] + x_origin, ys[0] + y_origin, xs[-1] + x_origin, ys[-1] + y_origin),
        table_bbox,
    ):
        if abs(observed - expected) > padding:
            return cells
    if any(np.mean(horizontal[y, xs[0] : xs[-1] + 1] > 0) < 0.95 for y in ys):
        return cells

    occupied = set()
    for word in pdf_cells:
        l, t, r, b = word["bbox"]
        column = bisect_right(xs, (l + r) / 2 - x_origin) - 1
        row = bisect_right(ys, (t + b) / 2 - y_origin) - 1
        occupied.add((row, column))

    aligned = []
    for row, row_cells in by_row.items():
        y0, y1 = ys[row : row + 2]
        if y1 - y0 < 5:
            return cells
        dividers = set()
        for column, x in enumerate(xs):
            line = ink[y0 + 2 : y1 - 1, max(0, x - 1) : x + 2]
            if np.mean(np.any(line, axis=1)) >= 0.75:
                dividers.add(column)
        previous = 0
        for cell in sorted(row_cells, key=lambda cell: cell["column_id"]):
            start = cell["column_id"]
            end = start + cell.get("colspan_val", 1)
            if start != previous or start not in dividers or end not in dividers:
                return cells
            previous = end
            if any(col in dividers for col in range(start + 1, end)) and (
                cell["label"] != "ecel"
                or any((row, col) in occupied for col in range(start, end))
            ):
                return cells
            x0, x1 = xs[start] + x_origin, xs[end] + x_origin
            left, _, right, _ = cell["bbox"]
            if cell["label"] in ("ched", "rhed") and not x0 <= (left + right) / 2 <= x1:
                return cells
            aligned.append({**cell, "bbox": [x0, y0 + y_origin, x1, y1 + y_origin]})
        if previous != column_count:
            return cells
    return aligned
