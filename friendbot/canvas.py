import hashlib
import math
import struct
import zlib
from collections.abc import Sequence
from itertools import pairwise

Colour = tuple[int, int, int]
Point = tuple[float, float]

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
MIX_ONE = 0xBF58476D1CE4E5B9
MIX_TWO = 0x94D049BB133111EB
FLOAT_BITS = 53
BYTE = 0xFF
WHITE = 0xFFFFFF
SCALE = 2
CHANNELS = 3
PIXEL_BITS = 8 * CHANNELS
MAX_SIDE = 2048
PNG_HEAD = b"\x89PNG\r\n\x1a\n"
PNG_LEVEL = 6


class Dice:
    def __init__(self, seed: str) -> None:
        super().__init__()
        digest = hashlib.sha256(seed.encode()).digest()
        self.state = int.from_bytes(digest[:8], "big")
        assert 0 <= self.state <= MASK, "state fits 64 bits"

    def bits(self) -> int:
        self.state = (self.state + GAMMA) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * MIX_ONE) & MASK
        z = ((z ^ (z >> 27)) * MIX_TWO) & MASK
        result = z ^ (z >> 31)
        assert 0 <= result <= MASK, "draw fits 64 bits"
        return result

    def unit(self) -> float:
        result = (self.bits() >> (64 - FLOAT_BITS)) / (1 << FLOAT_BITS)
        assert 0 <= result < 1, "unit draw is in [0, 1)"
        return result

    def below(self, count: int) -> int:
        assert count > 0, "a draw needs a positive count"
        return self.bits() % count

    def whole(self, low: int, high: int) -> int:
        assert low <= high, "range is ordered"
        return low + self.below(high - low + 1)

    def between(self, low: float, high: float) -> float:
        result = low + (high - low) * self.unit()
        assert min(low, high) <= result <= max(low, high), "draw is in range"
        return result

    def chance(self, odds: float) -> bool:
        assert 0 <= odds <= 1, "odds are a probability"
        return self.unit() < odds

    def pick[T](self, items: Sequence[T]) -> T:
        assert len(items) > 0, "a pick needs items"
        return items[self.below(len(items))]

    def shuffled[T](self, items: Sequence[T]) -> list[T]:
        found = list(items)
        for n in range(len(found) - 1, 0, -1):
            m = self.below(n + 1)
            found[n], found[m] = found[m], found[n]
        assert len(found) == len(items), "a shuffle keeps every item"
        return found


def rgb(value: int) -> Colour:
    assert 0 <= value <= WHITE, "colour is 24 bits"
    return (value >> 16, (value >> 8) & BYTE, value & BYTE)


def mix(first: Colour, second: Colour, part: float) -> Colour:
    part = min(1.0, max(0.0, part))
    r, g, b = (round(a + (c - a) * part) for a, c in zip(first, second, strict=True))
    assert all(0 <= c <= BYTE for c in (r, g, b)), "mixed colour is 8 bits"
    return (r, g, b)


def average(first: int, second: int, mask: int) -> int:
    result = (first & second) + (((first ^ second) & mask) >> 1)
    assert result >= 0, "an average of bytes is not negative"
    return result


def chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    result = struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))
    assert len(result) == len(data) + 12, "chunk adds length, kind and check"
    return result


def encode_png(width: int, height: int, pixels: bytes) -> bytes:
    stride = width * CHANNELS
    assert len(pixels) == stride * height, "pixels fill the picture"
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        raw += pixels[y * stride : (y + 1) * stride]
    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = zlib.compress(bytes(raw), PNG_LEVEL)
    result = (
        PNG_HEAD + chunk(b"IHDR", head) + chunk(b"IDAT", data) + chunk(b"IEND", b"")
    )
    assert result.startswith(PNG_HEAD), "file starts with the PNG signature"
    return result


class Canvas:
    def __init__(self, width: int, height: int, paper: Colour) -> None:
        super().__init__()
        assert 0 < width <= MAX_SIDE, "width is in range"
        assert 0 < height <= MAX_SIDE, "height is in range"
        self.width = width
        self.height = height
        self.wide = width * SCALE
        self.high = height * SCALE
        self.rows = bytearray(bytes(paper) * (self.wide * self.high))
        self.clip = (0, 0, self.wide, self.high)

    def window(self, left: float, top: float, right: float, bottom: float) -> None:
        self.clip = (
            max(0, round(left * SCALE)),
            max(0, round(top * SCALE)),
            min(self.wide, round(right * SCALE)),
            min(self.high, round(bottom * SCALE)),
        )
        assert self.clip[2] <= self.wide, "clip stays inside the picture"
        assert self.clip[3] <= self.high, "clip stays inside the picture"

    def open(self) -> None:
        self.clip = (0, 0, self.wide, self.high)
        assert self.clip[0] == 0, "clip is the whole picture"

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
        assert first >= 0, "no line above the picture"
        return range(first, last)

    def rect(
        self, left: float, top: float, right: float, bottom: float, colour: Colour
    ) -> None:
        ink = bytes(colour)
        x0, x1 = round(left * SCALE), round(right * SCALE)
        assert len(ink) == CHANNELS, "ink is one pixel"
        for y in self.lines(top, bottom):
            self.span(y, x0, x1, ink)

    def ellipse(
        self, cx: float, cy: float, rx: float, ry: float, colour: Colour
    ) -> None:
        if rx <= 0 or ry <= 0:
            return
        ink = bytes(colour)
        mid, tall = cx * SCALE, ry * SCALE
        assert tall > 0, "ellipse has a height"
        for y in self.lines(cy - ry, cy + ry):
            dy = (y + 0.5 - cy * SCALE) / tall
            half = rx * SCALE * math.sqrt(max(0.0, 1 - dy * dy))
            self.span(y, round(mid - half), round(mid + half), ink)

    def disc(self, cx: float, cy: float, radius: float, colour: Colour) -> None:
        assert radius >= 0, "radius is not negative"
        self.ellipse(cx, cy, radius, radius, colour)

    def lune(
        self, centre: Point, radius: float, sides: tuple[float, float], colour: Colour
    ) -> None:
        ink = bytes(colour)
        (cx, cy), (near, far) = centre, sides
        assert -1 <= near <= far <= 1, "sides are parts of the half width"
        for y in self.lines(cy - radius, cy + radius):
            dy = (y + 0.5) / SCALE - cy
            half = math.sqrt(max(0.0, radius * radius - dy * dy)) * SCALE
            mid = cx * SCALE
            self.span(y, round(mid + near * half), round(mid + far * half), ink)

    def ring(
        self, cx: float, cy: float, radius: float, width: float, colour: Colour
    ) -> None:
        ink = bytes(colour)
        outer, inner = (radius + width / 2) * SCALE, (radius - width / 2) * SCALE
        mid = cx * SCALE
        assert width > 0, "ring has a width"
        for y in self.lines(cy - radius - width / 2, cy + radius + width / 2):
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
        ink = bytes(colour)
        edges: list[tuple[float, float, float, float]] = []
        for start, end in pairwise([*points, points[0]]):
            if start[1] == end[1]:
                continue
            (ax, ay), (bx, by) = sorted((start, end), key=lambda p: p[1])
            slope = (bx - ax) / (by - ay)
            edges.append((ay * SCALE, by * SCALE, ax * SCALE, slope))
        edges.sort()
        assert all(top < bottom for top, bottom, _, _ in edges), "edges go down"
        live: list[tuple[float, float, float, float]] = []
        used = 0
        tops = [p[1] for p in points]
        for y in self.lines(min(tops), max(tops)):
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
        assert width > 0, "line has a width"
        self.disc(ax, ay, half, colour)
        self.disc(bx, by, half, colour)
        if length == 0:
            return
        nx, ny = -(by - ay) / length * half, (bx - ax) / length * half
        quad = [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny)]
        self.polygon([*quad, (ax - nx, ay - ny)], colour)

    def path(self, points: Sequence[Point], width: float, colour: Colour) -> None:
        assert width > 0, "path has a width"
        for start, end in pairwise(points):
            self.line(start, end, width, colour)

    def fade(self, top: float, bottom: float, first: Colour, last: Colour) -> None:
        rows = self.lines(top, bottom)
        count = max(1, len(rows) - 1)
        assert count >= 1, "fade has a length"
        for n, y in enumerate(rows):
            self.span(y, 0, self.wide, bytes(mix(first, last, n / count)))

    def shrunk(self) -> bytes:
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
        assert len(out) == self.width * self.height * CHANNELS, "one pixel per four"
        return bytes(out)

    def png(self) -> bytes:
        result = encode_png(self.width, self.height, self.shrunk())
        assert result.endswith(chunk(b"IEND", b"")), "file ends with the end chunk"
        return result
