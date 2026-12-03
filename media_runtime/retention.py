"""Reclaim expired, finalized video segments without any remaining index rows."""
import csv
import math
from pathlib import Path
import re


def prune_unindexed_segments(session_dir, cutoff_offset, referenced_recording_paths):
    """Return count of deleted MP4s. All supplied references must be absolute paths.

    session_dir is Engine.media / run_id. Call for a single run with its frame
    references after pruning database rows, from the run's ingestion thread.
    cutoff_offset is measured on that capture's media timeline, in seconds.
    """
    cutoff = float(cutoff_offset)
    if not math.isfinite(cutoff):
        raise ValueError("invalid media cutoff")
    if cutoff <= 0:
        return 0
    session = Path(session_dir)
    if session.is_symlink() or session.parent.name != "media" or not re.fullmatch("[0-9a-f]{32}", session.name):
        raise ValueError("expected this run's media directory")
    session = session.resolve()
    references = set()
    for path in referenced_recording_paths:
        path = Path(path)
        if not path.is_absolute():
            raise ValueError("indexed recording paths must be absolute")
        references.add(path.resolve())

    removed = 0
    for index in (session / "recordings").glob("*/*/segments.csv"):
        if index.resolve() != index or not re.fullmatch("[0-9a-f]{32}", index.parent.name):
            continue
        with index.open(encoding="utf-8", newline="") as stream:
            for line in stream:
                # The current writer may still be appending its last CSV record.
                if not line.endswith("\n"):
                    continue
                try:
                    row = next(csv.reader([line], strict=True))
                    if len(row) != 3:
                        continue
                    name, start, end = row[0], float(row[1]), float(row[2])
                except (csv.Error, ValueError, StopIteration):
                    continue
                if not (math.isfinite(start) and math.isfinite(end) and start < end <= cutoff):
                    continue
                entry = Path(name)
                if not re.fullmatch(r"segment-[0-9]{6,}\.mp4", entry.name):
                    continue
                if entry.is_absolute():
                    if entry.parent != index.parent:
                        continue
                elif len(entry.parts) != 1:
                    continue
                file = index.parent / entry.name
                if file in references or file.is_symlink() or not file.is_file():
                    continue
                try:
                    file.unlink()
                    removed += 1
                except FileNotFoundError:
                    pass
    return removed
