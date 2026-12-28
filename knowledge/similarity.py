"""Deterministic BLOSUM62 global sequence alignment and leakage clustering."""

from __future__ import annotations

from dataclasses import dataclass


AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = (
    "4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0",
    "-1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3",
    "-2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3",
    "-2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3",
    "0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1",
    "-1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2",
    "-1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2",
    "0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3",
    "-2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3",
    "-1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3",
    "-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1",
    "-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2",
    "-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1",
    "-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1",
    "-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2",
    "1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2",
    "0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0",
    "-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3",
    "-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1",
    "0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4",
)
BLOSUM62 = {
    (left, right): value
    for left, row in zip(AMINO_ACIDS, _BLOSUM62_ROWS)
    for right, value in zip(AMINO_ACIDS, map(int, row.split()))
}


@dataclass(frozen=True)
class AlignmentResult:
    score: float
    identity: float
    coverage: float
    paired_columns: int
    aligned_left: str
    aligned_right: str


def global_alignment(
    left: str, right: str, *, gap_open: float = -10.0, gap_extend: float = -0.5
) -> AlignmentResult:
    """Needleman-Wunsch alignment with affine gaps and deterministic ties."""

    if not left or not right:
        raise ValueError("sequences must be non-empty")
    rows, columns = len(left) + 1, len(right) + 1
    negative = float("-inf")
    match = [[negative] * columns for _ in range(rows)]
    gap_left = [[negative] * columns for _ in range(rows)]
    gap_right = [[negative] * columns for _ in range(rows)]
    trace_match = [[0] * columns for _ in range(rows)]
    trace_left = [[0] * columns for _ in range(rows)]
    trace_right = [[0] * columns for _ in range(rows)]
    match[0][0] = 0.0
    for index in range(1, rows):
        gap_left[index][0] = gap_open + (index - 1) * gap_extend
        trace_left[index][0] = 1
    for index in range(1, columns):
        gap_right[0][index] = gap_open + (index - 1) * gap_extend
        trace_right[0][index] = 2
    for i in range(1, rows):
        for j in range(1, columns):
            previous = (match[i - 1][j - 1], gap_left[i - 1][j - 1], gap_right[i - 1][j - 1])
            trace_match[i][j] = max(range(3), key=lambda state: (previous[state], -state))
            match[i][j] = previous[trace_match[i][j]] + BLOSUM62[(left[i - 1], right[j - 1])]
            left_values = (match[i - 1][j] + gap_open, gap_left[i - 1][j] + gap_extend)
            trace_left[i][j] = max(range(2), key=lambda state: (left_values[state], -state))
            gap_left[i][j] = left_values[trace_left[i][j]]
            right_values = (match[i][j - 1] + gap_open, gap_right[i][j - 1] + gap_extend)
            trace_right[i][j] = 0 if right_values[0] >= right_values[1] else 2
            gap_right[i][j] = max(right_values)
    final = (match[-1][-1], gap_left[-1][-1], gap_right[-1][-1])
    state = max(range(3), key=lambda item: (final[item], -item))
    i, j = len(left), len(right)
    aligned_left: list[str] = []
    aligned_right: list[str] = []
    while i or j:
        if state == 0:
            aligned_left.append(left[i - 1]); aligned_right.append(right[j - 1])
            state = trace_match[i][j]; i -= 1; j -= 1
        elif state == 1:
            aligned_left.append(left[i - 1]); aligned_right.append("-")
            previous = trace_left[i][j]; i -= 1; state = previous
        else:
            aligned_left.append("-"); aligned_right.append(right[j - 1])
            state = trace_right[i][j]; j -= 1
    aligned_left.reverse(); aligned_right.reverse()
    left_text, right_text = "".join(aligned_left), "".join(aligned_right)
    paired = sum(a != "-" and b != "-" for a, b in zip(left_text, right_text))
    identical = sum(a == b and a != "-" for a, b in zip(left_text, right_text))
    return AlignmentResult(
        score=final[max(range(3), key=lambda item: (final[item], -item))],
        identity=identical / paired if paired else 0.0,
        coverage=paired / max(len(left), len(right)),
        paired_columns=paired,
        aligned_left=left_text,
        aligned_right=right_text,
    )


def is_near_duplicate(left: str, right: str, *, threshold: float = 0.8) -> bool:
    if left == right:
        return True
    result = global_alignment(left, right)
    return result.identity >= threshold and result.coverage >= threshold
