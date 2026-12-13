"""Provides miscellaneous utility assets used across multiple library modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cindra import resolve_recording_planes
import polars as pl
from natsort import natsorted
from ataraxis_time import PrecisionTimer, TimerPrecisions

if TYPE_CHECKING:
    from pathlib import Path, PurePath
    from collections.abc import Sequence

_NATURAL_RANK_PREFIX: str = "__natural_rank_"
"""The prefix of the temporary rank columns a natural sort adds and drops. The prefix keeps a rank column distinct
from every column the sorted frame already carries.
"""

_DELAY_TIMER: PrecisionTimer = PrecisionTimer(precision=TimerPrecisions.MILLISECOND)
"""The shared timer ``delay_terminal`` uses to delay the runtime's execution."""


def delay_terminal() -> None:
    """Delays the runtime execution for 100 milliseconds, so consecutive terminal printouts stay visually separated."""
    _DELAY_TIMER.delay(delay=100, allow_sleep=True, block=False)


def natural_sort(frame: pl.DataFrame, by: Sequence[str], *, nulls_last: bool = False) -> pl.DataFrame:
    """Orders a frame on the named string columns the way a reader reads them, so 2 precedes 10.

    Notes:
        Each column is ranked over its distinct values alone and the frame is then ordered on the resulting integers.
        A column holds far fewer distinct identifiers than rows, so the text comparison runs over the small set and the
        row ordering stays a native integer sort.

    Args:
        frame: The frame to order.
        by: The names of the columns on which to order, in precedence order.
        nulls_last: Determines whether rows holding no value for a column sort after the rows that do.

    Returns:
        The ordered frame, carrying the same columns it was given.
    """
    ranked = frame
    rank_columns: list[str] = []
    for column in by:
        ranks = {value: rank for rank, value in enumerate(natsorted(frame[column].unique().drop_nulls().to_list()))}
        rank_column = f"{_NATURAL_RANK_PREFIX}{column}"
        ranked = ranked.with_columns(
            pl.col(column).replace_strict(ranks, default=None, return_dtype=pl.UInt32).alias(rank_column)
        )
        rank_columns.append(rank_column)

    return ranked.sort(by=rank_columns, nulls_last=nulls_last).drop(rank_columns)


def multi_recording_dataset_name(animal_id: str, dataset_name: str) -> str:
    """Returns the cindra multi-recording dataset name under which one animal's recordings are tracked within a
    forged dataset.

    Notes:
        Qualifying the dataset name with the animal identifier keeps an animal's multi-recording outputs separate
        when a dataset spans several animals.

    Args:
        animal_id: The identifier of the animal whose recordings are tracked together.
        dataset_name: The unqualified forged dataset name.

    Returns:
        The ``{animal_id}_{dataset_name}`` name under which cindra records the animal's multi-recording output.
    """
    return f"{animal_id}_{dataset_name}"


def detect_recorded_imaging(output_root: Path, data_path: Path) -> bool:
    """Determines whether a session recorded two-photon imaging readable by cindra.

    Notes:
        cindra resolves a recording from the acquisition parameters in the session's cindra output, or from the
        parameters file written into the raw imaging directory at acquisition time. A raw imaging directory without that
        file holds no imaging readable by cindra.

    Args:
        output_root: The session's processed data root, under which cindra writes its output.
        data_path: The session's raw two-photon imaging directory.

    Returns:
        True when cindra resolves the session's recording, and False otherwise.

    Raises:
        ValueError: If the session's cindra acquisition parameters file is malformed.
    """
    return resolve_recording_planes(output_root=output_root, data_path=data_path).resolved


def posix_text(path: PurePath) -> str:
    """Renders one path as the forward-slash text that every host and every stored record reads.

    Notes:
        A path composed on Windows separates its components with a backslash, which a POSIX compute server reads as a
        literal character inside a name rather than as a separator. Rendering here holds every path this library sends
        to the server, and every path it records as part of a job's identity, to the one form both platforms parse.

    Args:
        path: The path to render.

    Returns:
        The path as forward-slash separated text.
    """
    return path.as_posix()


def count_feather_rows(feather_path: Path) -> int:
    """Counts the rows one feather holds, reading the file's own metadata rather than its values.

    Notes:
        A feather's IPC footer states the rows held by every record batch the file carries, so a length query
        projects no column at all and answers from that footer. The read therefore costs the same on a feather of any
        height.

    Args:
        feather_path: The path to the feather whose height is read.

    Returns:
        The rows the feather holds.
    """
    return int(pl.scan_ipc(source=feather_path).select(pl.len()).collect().item())
