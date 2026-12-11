# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Recover TableFormer cell boxes from visible table borders.

A ruling is a line drawn around or between table cells. The rendered page
contains these lines, including the lines around cells that have no text.
Use them to check the predicted geometry before either caller fills cells
with text.
"""

from bisect import bisect_right

import cv2
import numpy as np

from docling_ibm_models.tableformer.data_management.table_geometry import (
    align_cells_by_geometry,
    misordered_rows,
)


def _rule_positions(mask: np.ndarray, axis: int) -> list[int]:
    """Find the center pixel of each long rule in a directional mask.

    Sum foreground coverage along the rule direction. Use axis 0 to count
    down each column and return x coordinates of vertical rules. Use axis 1
    to count across each row and return y coordinates of horizontal rules.
    Require at least 75% coverage along that direction. A thick rule can
    occupy consecutive columns or rows, so collapse each run to a single
    position at its midpoint.
    """
    coverage = np.count_nonzero(mask, axis=axis)
    hits = np.flatnonzero(coverage >= 0.75 * mask.shape[axis])
    runs = np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
    return [int((run[0] + run[-1]) // 2) for run in runs if run.size]


def align_table_cells(
    cells: list[dict],
    image: np.ndarray | None,
    table_bbox: list[float],
    pdf_cells: list[dict],
) -> list[dict]:
    """Repair a detected inversion before either caller assigns text.

    Use the predicted cells and text coordinates when they support a common
    grid. When these inputs give ambiguous boundaries, use visible rulings
    as independent evidence.
    """
    if not pdf_cells:
        return cells
    rows = misordered_rows(cells)
    if rows is None:
        return cells
    aligned = align_cells_by_geometry(rows, table_bbox, pdf_cells)
    if aligned is not None:
        return aligned
    return align_cells_to_rulings(cells, image, table_bbox, pdf_cells, rows=rows)


def align_cells_to_rulings(
    cells: list[dict],
    image: np.ndarray | None,
    table_bbox: list[float],
    pdf_cells: list[dict],
    *,
    rows: list[list[dict]] | None = None,
) -> list[dict]:
    """Fit the boxes of a misordered table to a verified grid of rulings.

    TableFormer predicts logical positions (row, column and span) and boxes
    in the page image. When these disagree, the box for a logical column can
    sit over a different physical column. This can shift an entire row or
    make two logical cells compete for the same text. PDF word boxes show
    where the text sits. They leave the boundaries of cells and the extent
    of empty cells unspecified. The visible borders in the page image give
    another source of geometry.

    Parameters
    ----------
    cells : list of dict
        Predicted cells with zero-based row and column IDs, optional spans,
        labels and page-pixel boxes in left, top, right, bottom order.
    image : numpy.ndarray or None
        The uint8 page raster supplied to TableFormer, in grayscale, RGB
        or RGBA. Boxes use this raster's pixel coordinates, with the origin
        at the top left. The caller converts coordinates from the resized
        inference crop to this page raster before calling this function.
    table_bbox : list of float
        The detected table region in the same page-pixel coordinates. It
        limits the image area to inspect.
    pdf_cells : list of dict
        Extracted text tokens with boxes in the same page-pixel coordinates.
        This function uses their centers to check which ruled slots have
        text. The caller assigns text after this function returns.
    rows : list of lists of dict or None
        Rows already checked for an inversion by the geometry-first path.
        A direct call can let this function run that check.

    Returns
    -------
    list of dict
        New cell dictionaries with boxes fitted to the ruled grid when all
        checks pass. The original IDs, offsets, labels and spans carry over.
        Return the original list when any check fails.

    Notes
    -----
    1. Check for evidence of a column-order error before reading the image.
       Compare the boxes of cells marked as nonempty that occupy a single
       column, in logical column order. At least one row must have strictly
       increasing left edges and another must have a box entirely to the
       left of the preceding logical cell. The current checks require
       consecutive row IDs and cells that each occupy one row.

    2. Crop around the table with an 8-pixel margin to include outer borders
       near the detected bounds. Convert the crop to grayscale and apply
       Otsu's threshold. Otsu chooses one threshold from the crop's intensity
       histogram. Inverse thresholding puts dark strokes in the foreground
       so the following operations can find lines in them.

    3. Apply OpenCV's morphological opening, which erodes then dilates,
       separately with a tall, one-pixel-wide kernel and a wide,
       one-pixel-tall kernel. The kernel length is one third of the crop
       dimension along its direction. Short strokes from text tend to
       disappear. Long straight strokes survive in the mask for their
       direction. Project each mask with ``_rule_positions`` to turn those
       strokes into candidate x and y boundaries.

    4. Check the grid before using it. A table with N columns and M rows
       needs N+1 x boundaries and M+1 y boundaries. The outermost lines
       must be within 8 pixels of the detected table region. Each horizontal
       rule must cover at least 95% of the width between the outer x
       boundaries. These checks constrain which strokes can count as the
       grid.

    5. Check every row against the confirmed grid. Read vertical dividers
       within that row from the thresholded crop. A full table column can
       have a divider below a section heading without having one through the
       heading. Each cell needs a visible divider at its left and right
       edges, and the cells must cover the row without gaps. An interior
       divider is evidence against a predicted horizontal span. The function
       accepts that divider only if the model labeled the span empty and no
       text-token center falls inside it. The original center of a header
       box must also fall within the proposed column or span.

    6. Rebuild each box from its logical position. For example, with page x
       boundaries 20, 170, 260 and 340, logical column 0 gets x bounds
       [20, 170] even if the model put its box over column 1. The row ID
       supplies the y bounds. Add the crop's origin to convert the detected
       lines back to page coordinates, then pass the boxes to the caller
       for text assignment.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim not in (2, 3)
        or image.dtype != np.uint8
        or not cells
        or not pdf_cells
    ):
        return cells

    if rows is None:
        rows = misordered_rows(cells)
        if rows is None:
            return cells
    row_count = len(rows)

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
    for row, row_cells in enumerate(rows):
        y0, y1 = ys[row : row + 2]
        if y1 - y0 < 5:
            return cells
        # The long vertical kernel can remove valid dividers confined to a
        # single row. Use the thresholded pixels to check this row's spans.
        dividers = set()
        for column, x in enumerate(xs):
            line = ink[y0 + 2 : y1 - 1, max(0, x - 1) : x + 2]
            if np.mean(np.any(line, axis=1)) >= 0.75:
                dividers.add(column)
        previous = 0
        for cell in row_cells:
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
