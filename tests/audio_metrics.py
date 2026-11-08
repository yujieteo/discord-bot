import math
import statistics
from array import array


def centroid(raw: bytes) -> float:
    samples = array("h", raw)
    energy = sum(value * value for value in samples)
    return sum(index * value * value for index, value in enumerate(samples)) / energy


def fundamental(raw: bytes, rate: int) -> float:
    samples = array("h", raw)[::4]
    sample_rate = rate / 4
    width = round(sample_rate * 0.04)
    hop = round(sample_rate * 0.02)
    values: list[float] = []
    for start in range(0, len(samples) - width, hop):
        frame = samples[start : start + width]
        mean = sum(frame) / width
        centered = [value - mean for value in frame]
        if sum(value * value for value in centered) / width < 300**2:
            continue
        scores: dict[int, float] = {}
        for lag in range(round(sample_rate / 600), round(sample_rate / 60)):
            left, right = centered[:-lag], centered[lag:]
            norm = math.sqrt(sum(v * v for v in left) * sum(v * v for v in right)) or 1
            scores[lag] = sum(a * b for a, b in zip(left, right, strict=True)) / norm
        peak = max(scores.values())
        peaks = [
            lag
            for lag in range(min(scores) + 1, max(scores))
            if scores[lag] >= max(0.65, peak * 0.9)
            and scores[lag] > scores[lag - 1]
            and scores[lag] >= scores[lag + 1]
        ]
        if peaks:
            values.append(sample_rate / min(peaks))
    return statistics.median(values)
