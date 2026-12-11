# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Infer a table grid from predicted cell boxes and PDF token geometry."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from statistics import median


def misordered_rows(cells: list[dict]) -> list[list[dict]] | None:
    """Find an inversion while retaining evidence of the intended direction.

    Use the predicted column order and the physical positions of single-column
    cells. A row is inverted when a cell lies entirely to the left of the
    preceding logical cell. Require an ordered row as an independent example
    of the expected direction.
    """
    by_row: dict[int, list[dict]] = {}
    for cell in cells:
        if cell.get("rowspan_val", 1) != 1:
            return None
        by_row.setdefault(cell["row_id"], []).append(cell)
    if sorted(by_row) != list(range(len(by_row))):
        return None

    rows = [
        sorted(by_row[index], key=lambda cell: cell["column_id"])
        for index in range(len(by_row))
    ]
    ordered = inverted = False
    for row in rows:
        boxes = [
            cell["bbox"]
            for cell in row
            if cell["label"] != "ecel"
            and cell.get("colspan_val", 1) == 1
            and cell["bbox"][0] < cell["bbox"][2]
        ]
        if len(boxes) > 1:
            ordered |= all(a[0] < b[0] for a, b in pairwise(boxes))
            inverted |= any(a[0] >= b[2] for a, b in pairwise(boxes))
    return rows if ordered and inverted else None


def _words_by_row(
    rows: list[list[dict]], table_bbox: list[float], pdf_cells: list[dict]
) -> tuple[list[float], list[list[list[float]]]] | None:
    extents = []
    for row in rows:
        boxes = [cell["bbox"] for cell in row if cell["bbox"][1] < cell["bbox"][3]]
        if not boxes:
            return None
        filled_boxes = [
            cell["bbox"]
            for cell in row
            if cell["label"] != "ecel" and cell["bbox"][1] < cell["bbox"][3]
        ]
        bounds = filled_boxes or boxes
        extents.append((min(box[1] for box in bounds), max(box[3] for box in bounds)))

    edges = [table_bbox[1]]
    edges.extend((a[1] + b[0]) / 2 for a, b in pairwise(extents))
    edges.append(table_bbox[3])
    if not all(top < bottom for top, bottom in pairwise(edges)):
        return None

    words: list[list[list[float]]] = [[] for _ in rows]
    for token in pdf_cells:
        box = token["bbox"]
        _, top, _, bottom = box
        row = bisect_right(edges, (top + bottom) / 2) - 1
        if not 0 <= row < len(rows):
            return None
        # A proposed row boundary through a word makes the ownership ambiguous.
        if (row > 0 and top < edges[row]) or (
            row + 1 < len(rows) and bottom > edges[row + 1]
        ):
            return None
        words[row].append(box)
    return edges, words


def _physical_boxes(
    cells: list[dict], num_columns: int
) -> tuple[list[list[float]], list[float], list[float]] | None:
    if len(cells) != num_columns or any(
        cell["label"] == "ecel" or cell.get("colspan_val", 1) != 1 for cell in cells
    ):
        return None
    boxes = sorted((cell["bbox"] for cell in cells), key=lambda box: box[0])
    lefts = [box[0] for box in boxes]
    rights = [box[2] for box in boxes]
    if not all(a < b for a, b in pairwise(lefts)) or not all(
        a < b for a, b in pairwise(rights)
    ):
        return None
    return boxes, lefts, rights


def _word_owner(
    word: list[float],
    boxes: list[list[float]],
    lefts: list[float],
    rights: list[float],
) -> int | None:
    x = (word[0] + word[2]) / 2
    y = (word[1] + word[3]) / 2
    col = bisect_right(lefts, x) - 1
    if (
        0 <= col < len(boxes)
        and col == bisect_left(rights, x)
        and boxes[col][1] <= y <= boxes[col][3]
    ):
        return col
    return None


def _column_gaps(
    cells: list[dict], word_boxes: list[list[float]], num_columns: int
) -> list[tuple[float, float]] | None:
    """Measure gaps in a complete row using unambiguously supported boxes."""
    physical = _physical_boxes(cells, num_columns)
    if physical is None:
        return None
    support: list[list[list[float]]] = [[] for _ in cells]
    for word in word_boxes:
        col = _word_owner(word, *physical)
        if col is not None:
            support[col].append(word)
    if not all(support):
        return None

    gaps = [
        (max(word[2] for word in first), min(word[0] for word in second))
        for first, second in pairwise(support)
    ]
    return gaps if all(left <= right for left, right in gaps) else None


def align_cells_by_geometry(
    rows: list[list[dict]], table_bbox: list[float], pdf_cells: list[dict]
) -> list[dict] | None:
    """Infer cell boundaries when independent rows support the same grid.

    Use physical box order in complete rows. Each box needs a PDF word that
    it alone covers. Infer column boundaries from the gaps between those words.
    Require at least two rows to support the proposed boundaries. Retain the
    original word groups in rows whose predicted boxes each fit a distinct
    column. Adjust the boundaries to leave each word inside its cell's span.
    Decline when the proposed grid cannot satisfy those constraints.
    """
    if any(
        cell["label"] != "ecel"
        and (cell["bbox"][0] >= cell["bbox"][2] or cell["bbox"][1] >= cell["bbox"][3])
        for row in rows
        for cell in row
    ):
        return None
    row_geometry = _words_by_row(rows, table_bbox, pdf_cells)
    if row_geometry is None:
        return None
    ys, words = row_geometry

    num_columns = max(
        cell["column_id"] + cell.get("colspan_val", 1) for row in rows for cell in row
    )
    gaps = [
        gaps
        for row, tokens in zip(rows, words)
        if (gaps := _column_gaps(row, tokens, num_columns)) is not None
    ]
    if len(gaps) < 2:
        return None
    cuts = [
        median((left + right) / 2 for left, right in column) for column in zip(*gaps)
    ]
    if (
        sum(
            all(left <= cut <= right for cut, (left, right) in zip(cuts, row))
            for row in gaps
        )
        < 2
    ):
        return None
    left, _, right, _ = table_bbox
    xs = [left, *cuts, right]
    if not all(a < b for a, b in pairwise(xs)):
        return None

    lower_bounds = [left] * len(xs)
    upper_bounds = [right] * len(xs)
    for row, tokens in zip(rows, words):
        offsets = [cell["column_id"] for cell in row]
        ends = [start + cell.get("colspan_val", 1) for start, cell in zip(offsets, row)]
        if offsets[0] != 0 or ends[-1] != num_columns or offsets[1:] != ends[:-1]:
            return None
        physical = _physical_boxes(row, num_columns)
        if physical is not None and any(
            bisect_right(xs, (box[0] + box[2]) / 2) - 1 != index
            for index, box in enumerate(physical[0])
        ):
            physical = None
        for word in tokens:
            l, _, r, _ = word
            col = _word_owner(word, *physical) if physical is not None else None
            if col is None:
                col = bisect_right(xs, (l + r) / 2) - 1
                if not 0 <= col < num_columns:
                    return None
            owner = bisect_right(offsets, col) - 1
            start, end = offsets[owner], ends[owner]
            if start > 0:
                upper_bounds[start] = min(upper_bounds[start], l)
            if end < num_columns:
                lower_bounds[end] = max(lower_bounds[end], r)
    if any(lo > hi for lo, hi in zip(lower_bounds, upper_bounds)):
        return None
    # Adjust the cuts into the common whitespace without changing word ownership.
    xs = [min(max(x, lo), hi) for x, lo, hi in zip(xs, lower_bounds, upper_bounds)]
    if not all(a < b for a, b in pairwise(xs)):
        return None

    aligned = []
    for index, row in enumerate(rows):
        for cell in row:
            start = cell["column_id"]
            end = start + cell.get("colspan_val", 1)
            x0, x1 = xs[start], xs[end]
            l, _, r, _ = cell["bbox"]
            if cell["label"] in ("ched", "rhed") and not x0 <= (l + r) / 2 <= x1:
                return None
            aligned.append({**cell, "bbox": [x0, ys[index], x1, ys[index + 1]]})
    return aligned
