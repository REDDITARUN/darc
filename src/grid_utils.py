"""Encode / decode ARC grid integers to human-readable color name strings."""

from __future__ import annotations

COLOR_MAP: dict[int, str] = {
    0: "black",
    1: "blue",
    2: "red",
    3: "green",
    4: "yellow",
    5: "gray",
    6: "magenta",
    7: "orange",
    8: "cyan",
    9: "maroon",
}


def decode_grid(grid: list[list[int]]) -> str:
    """Convert a 2D integer grid to a color-name string representation.

    Example: [[0, 1], [2, 3]] ->
        "black blue\n red green"
    """
    rows: list[str] = []
    for row in grid:
        rows.append(" ".join(COLOR_MAP[cell] for cell in row))
    return "\n".join(rows)


def encode_grid(grid: list[list[int]]) -> str:
    """Format a 2D integer grid as a space-separated number string."""
    return "\n".join(" ".join(str(cell) for cell in row) for row in grid)


def format_pair(pair: dict, pair_idx: int, *, decoded: bool) -> dict[str, str]:
    """Format a single input/output pair.

    Returns dict with keys: label, input, output.
    """
    fmt = decode_grid if decoded else encode_grid
    result: dict[str, str] = {
        "label": f"Example {pair_idx + 1}",
        "input": fmt(pair["input"]),
    }
    if "output" in pair:
        result["output"] = fmt(pair["output"])
    return result
