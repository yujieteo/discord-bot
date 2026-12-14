import hashlib
import math
import struct
import zlib
from collections.abc import Sequence
from itertools import pairwise

from friendbot import fast

Colour = tuple[int, int, int]
Point = tuple[float, float]

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
MIX_ONE = 0xBF58476D1CE4E5B9
MIX_TWO = 0x94D049BB133111EB
FLOAT_BITS = 53
BYTE = 0xFF
SCALE = 2
CHANNELS = 3
PIXEL_BITS = 8 * CHANNELS
PNG_HEAD = b"\x89PNG\r\n\x1a\n"
PNG_LEVEL = 6


class Dice:
    def __init__(self, seed: str) -> None:
        digest = hashlib.sha256(seed.encode()).digest()
        self.state = int.from_bytes(digest[:8], "big")

    def bits(self) -> int:
        self.state = (self.state + GAMMA) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * MIX_ONE) & MASK
        z = ((z ^ (z >> 27)) * MIX_TWO) & MASK
        return z ^ (z >> 31)

    def unit(self) -> float:
        return (self.bits() >> (64 - FLOAT_BITS)) / (1 << FLOAT_BITS)

    def below(self, count: int) -> int:
        return self.bits() % count

    def whole(self, low: int, high: int) -> int:
        return low + self.below(high - low + 1)

    def between(self, low: float, high: float) -> float:
        return low + (high - low) * self.unit()

    def chance(self, odds: float) -> bool:
        return self.unit() < odds

    def pick[T](self, items: Sequence[T]) -> T:
        return items[self.below(len(items))]

    def shuffled[T](self, items: Sequence[T]) -> list[T]:
        found = list(items)
        for n in range(len(found) - 1, 0, -1):
            m = self.below(n + 1)
            found[n], found[m] = found[m], found[n]
        return found


def rgb(value: int) -> Colour:
    return (value >> 16, (value >> 8) & BYTE, value & BYTE)


def mix(first: Colour, second: Colour, part: float) -> Colour:
    part = min(1.0, max(0.0, part))
    r, g, b = (round(a + (c - a) * part) for a, c in zip(first, second, strict=True))
    return (r, g, b)


def average(first: int, second: int, mask: int) -> int:
    return (first & second) + (((first ^ second) & mask) >> 1)


def chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def encode_png(width: int, height: int, pixels: bytes) -> bytes:
    native_png = fast.encode_png_rgb24(pixels, width, height)
    if native_png is not None:
        return native_png
    raw = fast.png_pack_scanlines(pixels, width, height)
    if raw is None:
        stride = width * CHANNELS
        row_stride = stride + 1
        raw = bytearray(height * row_stride)
        mv = memoryview(pixels)
        for y in range(height):
            dst = y * row_stride + 1
            src = y * stride
            raw[dst : dst + stride] = mv[src : src + stride]
    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = zlib.compress(raw, PNG_LEVEL)
    return PNG_HEAD + chunk(b"IHDR", head) + chunk(b"IDAT", data) + chunk(b"IEND", b"")


class Canvas:
    __slots__ = ("_rows_view", "clip", "height", "high", "rows", "wide", "width")

    def __init__(self, width: int, height: int, paper: Colour) -> None:
        self.width = width
        self.height = height
        self.wide = width * SCALE
        self.high = height * SCALE
        self.clip = (0, 0, self.wide, self.high)
        filled = fast.canvas_new_filled(self.wide, self.high, paper)
        if filled is not None:
            self.rows = filled
            self._rows_view = None
        elif fast.is_available():
            self.rows = bytearray(self.wide * self.high * CHANNELS)
            self._rows_view = (
                None if fast.has_c_ext() else fast.canvas_u8_view(self.rows)
            )
            fast.canvas_fill_rect(
                self.rows,
                self.wide,
                self.clip,
                0,
                self.wide,
                0,
                self.high,
                paper,
                rows_view=self._rows_view,
            )
        else:
            self.rows = bytearray(bytes(paper) * (self.wide * self.high))
            self._rows_view = None

    def window(self, left: float, top: float, right: float, bottom: float) -> None:
        self.clip = (
            max(0, round(left * SCALE)),
            max(0, round(top * SCALE)),
            min(self.wide, round(right * SCALE)),
            min(self.high, round(bottom * SCALE)),
        )

    def open(self) -> None:
        self.clip = (0, 0, self.wide, self.high)

    def span(self, y: int, left: int, right: int, ink: bytes) -> None:
        x0, y0, x1, y1 = self.clip
        if not y0 <= y < y1:
            return
        left, right = max(left, x0), min(right, x1)
        if left >= right:
            return
        start = (y * self.wide + left) * CHANNELS
        self.rows[start : start + (right - left) * CHANNELS] = ink * (right - left)

    def lines(self, top: float, bottom: float) -> range:
        first = max(self.clip[1], math.ceil(top * SCALE - 0.5))
        last = min(self.clip[3], math.ceil(bottom * SCALE - 0.5))
        return range(first, last)

    def rect(
        self, left: float, top: float, right: float, bottom: float, colour: Colour
    ) -> None:
        x0, x1 = round(left * SCALE), round(right * SCALE)
        rows = self.lines(top, bottom)
        if rows and fast.canvas_fill_rect(
            self.rows,
            self.wide,
            self.clip,
            x0,
            x1,
            rows.start,
            rows.stop,
            colour,
            rows_view=self._rows_view,
        ):
            return
        ink = bytes(colour)
        for y in rows:
            self.span(y, x0, x1, ink)

    def ellipse(
        self, cx: float, cy: float, rx: float, ry: float, colour: Colour
    ) -> None:
        if rx <= 0 or ry <= 0:
            return
        mid, tall = cx * SCALE, ry * SCALE
        rows = self.lines(cy - ry, cy + ry)
        if rows and fast.canvas_fill_ellipse(
            self.rows,
            self.wide,
            self.clip,
            mid,
            cy * SCALE,
            rx * SCALE,
            tall,
            rows.start,
            rows.stop,
            colour,
            rows_view=self._rows_view,
        ):
            return
        ink = bytes(colour)
        for y in rows:
            dy = (y + 0.5 - cy * SCALE) / tall
            half = rx * SCALE * math.sqrt(max(0.0, 1 - dy * dy))
            self.span(y, round(mid - half), round(mid + half), ink)

    def disc(self, cx: float, cy: float, radius: float, colour: Colour) -> None:
        self.ellipse(cx, cy, radius, radius, colour)

    def lune(
        self, centre: Point, radius: float, sides: tuple[float, float], colour: Colour
    ) -> None:
        ink = bytes(colour)
        (cx, cy), (near, far) = centre, sides
        for y in self.lines(cy - radius, cy + radius):
            dy = (y + 0.5) / SCALE - cy
            half = math.sqrt(max(0.0, radius * radius - dy * dy)) * SCALE
            mid = cx * SCALE
            self.span(y, round(mid + near * half), round(mid + far * half), ink)

    def ring(
        self, cx: float, cy: float, radius: float, width: float, colour: Colour
    ) -> None:
        outer, inner = (radius + width / 2) * SCALE, (radius - width / 2) * SCALE
        mid = cx * SCALE
        rows = self.lines(cy - radius - width / 2, cy + radius + width / 2)
        if rows and fast.canvas_fill_ring(
            self.rows,
            self.wide,
            self.clip,
            mid,
            cy * SCALE,
            outer,
            inner,
            rows.start,
            rows.stop,
            colour,
            rows_view=self._rows_view,
        ):
            return
        ink = bytes(colour)
        for y in rows:
            dy = y + 0.5 - cy * SCALE
            far = math.sqrt(max(0.0, outer * outer - dy * dy))
            near = math.sqrt(inner * inner - dy * dy) if abs(dy) < inner else 0.0
            if near > 0:
                self.span(y, round(mid - far), round(mid - near), ink)
                self.span(y, round(mid + near), round(mid + far), ink)
            else:
                self.span(y, round(mid - far), round(mid + far), ink)

    def polygon(self, points: Sequence[Point], colour: Colour) -> None:
        if len(points) < CHANNELS:
            return
        tops = [p[1] for p in points]
        rows = self.lines(min(tops), max(tops))
        if rows and fast.canvas_fill_polygon(
            self.rows,
            self.wide,
            self.clip,
            points,
            float(SCALE),
            rows.start,
            rows.stop,
            colour,
        ):
            return
        ink = bytes(colour)
        edges: list[tuple[float, float, float, float]] = []
        for start, end in pairwise([*points, points[0]]):
            if start[1] == end[1]:
                continue
            (ax, ay), (bx, by) = sorted((start, end), key=lambda p: p[1])
            slope = (bx - ax) / (by - ay)
            edges.append((ay * SCALE, by * SCALE, ax * SCALE, slope))
        edges.sort()
        live: list[tuple[float, float, float, float]] = []
        used = 0
        for y in rows:
            mid = y + 0.5
            while used < len(edges) and edges[used][0] <= mid:
                live.append(edges[used])
                used += 1
            live = [e for e in live if e[1] > mid]
            xs = sorted(x + (mid - top) * slope for top, _, x, slope in live)
            for left, right in zip(xs[::2], xs[1::2], strict=False):
                self.span(y, round(left), round(right), ink)

    def line(self, start: Point, end: Point, width: float, colour: Colour) -> None:
        (ax, ay), (bx, by) = start, end
        length = math.hypot(bx - ax, by - ay)
        half = width / 2
        self.disc(ax, ay, half, colour)
        self.disc(bx, by, half, colour)
        if length == 0:
            return
        nx, ny = -(by - ay) / length * half, (bx - ax) / length * half
        quad = [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny)]
        self.polygon([*quad, (ax - nx, ay - ny)], colour)

    def path(self, points: Sequence[Point], width: float, colour: Colour) -> None:
        for start, end in pairwise(points):
            self.line(start, end, width, colour)

    def fade(self, top: float, bottom: float, first: Colour, last: Colour) -> None:
        rows = self.lines(top, bottom)
        if rows and fast.canvas_fill_fade(
            self.rows,
            self.wide,
            self.clip,
            rows.start,
            rows.stop,
            first,
            last,
            rows_view=self._rows_view,
        ):
            return
        count = max(1, len(rows) - 1)
        for n, y in enumerate(rows):
            self.span(y, 0, self.wide, bytes(mix(first, last, n / count)))

    def shrunk(self) -> bytes:
        native = fast.canvas_downsample_2x(self.rows, self.width, self.height)
        if native is not None:
            return native
        data = bytes(self.rows)
        stride = self.wide * CHANNELS
        mask = int.from_bytes(b"\xfe" * len(data), "big")
        whole = int.from_bytes(data, "big")
        side = average(whole, whole >> PIXEL_BITS, mask)
        both = average(side, side >> (stride * 8), mask).to_bytes(len(data), "big")
        out = bytearray()
        for y in range(1, self.high, SCALE):
            row = both[y * stride : (y + 1) * stride]
            small = bytearray(self.width * CHANNELS)
            for channel in range(CHANNELS):
                small[channel::CHANNELS] = row[CHANNELS + channel :: CHANNELS * SCALE]
            out += small
        return bytes(out)

    def png(self) -> bytes:
        return encode_png(self.width, self.height, self.shrunk())
