"""Screen native-grid construction pixels against a reviewer-supplied polygon."""

from collections import deque

import numpy as np
from PIL import Image, ImageDraw


def polygon_mask(shape, vertices):
    height, width = shape
    if not isinstance(vertices, list) or not 3 <= len(vertices) <= 512:
        raise ValueError("Draw a polygon with 3–512 vertices")
    for point in vertices:
        if (not isinstance(point, list) or len(point) != 2
                or any(type(axis) is not int for axis in point)
                or not 0 <= point[0] < width or not 0 <= point[1] < height):
            raise ValueError("Each vertex must be a pixel on the after image")
    points = [tuple(point) for point in vertices]
    if len(set(points)) != len(points):
        raise ValueError("Each polygon vertex must be unique")
    size = len(points)
    edges = list(zip(points, points[1:] + points[:1]))
    twice_area = sum(x * y_next - y * x_next for (x, y), (x_next, y_next) in edges)
    if not twice_area:
        raise ValueError("Draw a polygon that encloses a nonzero area")

    def orientation(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    for index, (a, b) in enumerate(edges):
        for other_index in range(index + 2, size):
            if index == 0 and other_index == size - 1:
                continue
            c, d = edges[other_index]
            overlaps = all(max(min(a[k], b[k]), min(c[k], d[k]))
                           <= min(max(a[k], b[k]), max(c[k], d[k])) for k in (0, 1))
            if overlaps and orientation(a, b, c) * orientation(a, b, d) <= 0 and (
                orientation(c, d, a) * orientation(c, d, b) <= 0
            ):
                raise ValueError("Polygon edges must not cross")
    permitted = Image.new("1", (width, height))
    ImageDraw.Draw(permitted).polygon(points, fill=1)
    return np.asarray(permitted)


def screen_construction(construction, permitted):
    """Group construction by 8-connectivity before measuring each outside fraction."""
    if construction.ndim != 2 or construction.shape != permitted.shape:
        raise ValueError("Construction and permitted area must share a pixel grid")
    outside = construction & ~permitted
    if not outside.any():
        return [], outside
    height, width = construction.shape
    stride = width + 2
    remaining = bytearray(np.pad(construction, 1).tobytes())
    # Outside remains immutable so component totals and outside totals share the same grid.
    outside_padded = np.pad(outside, 1).tobytes()
    offsets = (-stride - 1, -stride, -stride + 1, -1, 1, stride - 1, stride, stride + 1)
    regions = []
    for seed in np.flatnonzero(np.frombuffer(outside_padded, dtype=np.uint8)):
        seed = int(seed)
        if not remaining[seed]:
            continue
        remaining[seed] = 0
        pending = deque([seed])
        total_pixels = outside_pixels = 0
        left, top, right, bottom = width, height, -1, -1
        while pending:
            pixel = pending.popleft()
            total_pixels += 1
            if outside_padded[pixel]:
                outside_pixels += 1
                row, column = divmod(pixel, stride)
                left, top = min(left, column - 1), min(top, row - 1)
                right, bottom = max(right, column - 1), max(bottom, row - 1)
            for offset in offsets:
                neighbor = pixel + offset
                if remaining[neighbor]:
                    remaining[neighbor] = 0
                    pending.append(neighbor)
        regions.append({
            "outside_pixels": outside_pixels,
            "region_pixels": total_pixels,
            "outside_percentage": 100 * outside_pixels / total_pixels,
            "outside_bounds": [left, top, right, bottom],
        })
    regions.sort(key=lambda region: region["outside_pixels"], reverse=True)
    return regions, outside
