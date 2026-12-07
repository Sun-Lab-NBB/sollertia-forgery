"""Provides assets for assembling runtime and experiment datasets from processed session data, including runtime
state, trial, cue, trigger zone, and guidance state data sources.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from numba import njit
import numpy as np
import polars as pl
from ataraxis_data_structures import interpolate_data

from .metadata import BehaviorDataFiles

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from sollertia_shared_assets import MesoscopeExperimentConfiguration


_CUE_UNDEFINED: int = 255
"""The sentinel value used to mask the cue column when the system is not in the run state, equal to the maximum value
of UInt8 so it does not collide with the cue codes any Mesoscope-VR task template assigns."""

_TRIAL_UNDEFINED: int = 65535
"""The sentinel value used to mask the trial column when the system is not in the run state, equal to the maximum
value of UInt16 so it sits outside the expected trial ID range for any realistic session."""

_SYSTEM_STATE_IDLE: int = 0
"""The system state code the acquisition system reports while it is not conducting a session. Every session type
leaves this state first at its canonical start and returns to it on each pause, so the first entry carrying a different
code marks the moment the session's data begins."""

_RUNTIME_STATE_IDLE: int = 0
"""The runtime state code for the implicit idle state, which the experiment configuration never lists."""

_WATER_COLUMN: str = "water_uL"
"""The assembled column carrying the running total of dispensed water, counted from the start of the valve log."""

_ELAPSED_COLUMN: str = "elapsed_minutes"
"""The assembled column carrying the minutes elapsed since the first sample of the session's reference clock."""

_MICROSECONDS_PER_MINUTE: int = 60 * 1_000_000
"""The number of microseconds in one minute."""


def assemble_runtime_dataset(
    microcontroller_data_path: Path,
    runtime_data_path: Path,
    experiment_configuration: MesoscopeExperimentConfiguration,
    reference_time: NDArray[np.uint64],
) -> pl.DataFrame:
    """Assembles the target session's runtime and experiment dataset and aligns it to the reference time vector.

    Args:
        microcontroller_data_path: The path to the processed microcontroller-data directory holding the module-parsed
            encoder feather (the wheel-distance source for interpolation).
        runtime_data_path: The path to the processed runtime-data directory holding the runtime-parsed feathers (VR
            cue, trigger zone, trial, runtime state, and the optional guidance feathers).
        experiment_configuration: The session's experiment configuration, supplying the mappings from integer trial
            type and runtime state codes to descriptive names.
        reference_time: The reference time vector to which to align the assembled dataset.

    Returns:
        A DataFrame aligned to the reference time vector with the columns ``trial``, ``trial_type``, ``cue``,
        ``in_trigger_zone``, and ``runtime_state``, plus the optional ``reinforcing_guided`` / ``aversive_guided``
        columns when the corresponding guidance feathers were produced.

    Raises:
        FileNotFoundError: If any of the required encoder, VR corridor, VR cue, trigger zone, trial, or runtime state
            feathers is missing from the processed data directories.
        InvalidOperationError: If a recorded trial type index or runtime state code has no entry in the experiment
            configuration's mappings.
    """
    # Adds "undefined" as a special value for masking non-run experiment states.
    trial_type_mapping = dict(enumerate(experiment_configuration.trial_structures.keys()))
    trial_type_categories = [*trial_type_mapping.values(), "undefined"]
    trial_enum_dtype = pl.Enum(trial_type_categories)
    runtime_state_mapping = {
        state_configuration.experiment_state_code: state_name
        for state_name, state_configuration in experiment_configuration.experiment_states.items()
    }
    runtime_state_mapping[_RUNTIME_STATE_IDLE] = "idle"
    runtime_state_enum_dtype = pl.Enum(list(runtime_state_mapping.values()))

    encoder_data_frame = pl.read_ipc(
        source=microcontroller_data_path.joinpath(BehaviorDataFiles.ENCODER), memory_map=True
    )
    corridor_data_frame = pl.read_ipc(source=runtime_data_path.joinpath(BehaviorDataFiles.VR_CORRIDOR), memory_map=True)
    trigger_zones_data_frame = pl.read_ipc(
        source=runtime_data_path.joinpath(BehaviorDataFiles.VR_TRIGGER_ZONE), memory_map=True
    )
    cue_data_frame = pl.read_ipc(source=runtime_data_path.joinpath(BehaviorDataFiles.VR_CUE), memory_map=True)
    trial_data_frame = pl.read_ipc(source=runtime_data_path.joinpath(BehaviorDataFiles.TRIAL), memory_map=True)
    runtime_state_data_frame = pl.read_ipc(
        source=runtime_data_path.joinpath(BehaviorDataFiles.RUNTIME_STATE), memory_map=True
    )

    # Extracts the trial distance and generates sequential trial numbers directly as numpy arrays, avoiding an
    # intermediate Polars DataFrame since both are only consumed by interpolate_data.
    trial_distance = trial_data_frame["traveled_distance_cm"].to_numpy()
    trial_numbers: NDArray[np.uint32] = np.arange(1, len(trial_data_frame) + 1, dtype=np.uint32)

    reference_distance = _resolve_corridor_distance(
        reference_time=reference_time,
        encoder_time=encoder_data_frame["time_us"].to_numpy(),
        encoder_distance=encoder_data_frame["traveled_distance_cm"].to_numpy(),
        corridor_onsets=corridor_data_frame["time_us"].to_numpy(),
        corridor_starts=corridor_data_frame["traveled_distance_cm"].to_numpy(),
    )

    # The processing pipeline produces separate reinforcing and aversive guidance files, each conditional on
    # whether the corresponding events were recorded during the session.
    reinforcing_guidance_file = runtime_data_path.joinpath(BehaviorDataFiles.REINFORCING_GUIDANCE)
    aversive_guidance_file = runtime_data_path.joinpath(BehaviorDataFiles.AVERSIVE_GUIDANCE)

    aligned_data: dict[str, NDArray[np.number]] = {
        "trial": interpolate_data(
            source_coordinates=trial_distance,
            source_values=trial_numbers,
            target_coordinates=reference_distance,
            is_discrete=True,
        ),
        "trial_type": interpolate_data(
            source_coordinates=trial_distance,
            source_values=trial_data_frame["trial_type_index"].to_numpy(),
            target_coordinates=reference_distance,
            is_discrete=True,
        ),
        "cue": interpolate_data(
            source_coordinates=cue_data_frame["traveled_distance_cm"].to_numpy(),
            source_values=cue_data_frame["vr_cue"].to_numpy(),
            target_coordinates=reference_distance,
            is_discrete=True,
        ),
        "in_trigger_zone": _check_trigger_zones(
            traversed_distance=reference_distance,
            trigger_zone_starts=trigger_zones_data_frame["trigger_zone_start_cm"].to_numpy(),
            trigger_zone_ends=trigger_zones_data_frame["trigger_zone_end_cm"].to_numpy(),
        ),
        "runtime_state": interpolate_data(
            source_coordinates=runtime_state_data_frame["time_us"].to_numpy(),
            source_values=runtime_state_data_frame["runtime_state"].to_numpy(),
            target_coordinates=reference_time,
            is_discrete=True,
        ),
    }

    if reinforcing_guidance_file.exists():
        reinforcing_data_frame = pl.read_ipc(source=reinforcing_guidance_file, memory_map=True)
        aligned_data["reinforcing_guided"] = interpolate_data(
            source_coordinates=reinforcing_data_frame["time_us"].to_numpy(),
            source_values=reinforcing_data_frame["reinforcing_guidance_state"].to_numpy().astype(np.uint8),
            target_coordinates=reference_time,
            is_discrete=True,
        )

    if aversive_guidance_file.exists():
        aversive_data_frame = pl.read_ipc(source=aversive_guidance_file, memory_map=True)
        aligned_data["aversive_guided"] = interpolate_data(
            source_coordinates=aversive_data_frame["time_us"].to_numpy(),
            source_values=aversive_data_frame["aversive_guidance_state"].to_numpy().astype(np.uint8),
            target_coordinates=reference_time,
            is_discrete=True,
        )

    return pl.DataFrame(aligned_data).with_columns(
        pl.col("trial_type").replace_strict(trial_type_mapping).cast(trial_enum_dtype),
        pl.col("runtime_state").replace_strict(runtime_state_mapping).cast(runtime_state_enum_dtype),
        pl.col("trial").cast(pl.UInt16),
    )


def mask_non_run_experiment_data(experiment_data: pl.DataFrame) -> pl.DataFrame:
    """Masks cue, trial, and trial_type column values for non-run (idle or rest) system states.

    Sets cue and trial to the maximum value of their unsigned integer dtypes and trial_type to the "undefined" Enum
    member.

    Args:
        experiment_data: The experiment dataset containing system_state, cue, trial, and trial_type columns.

    Returns:
        The experiment dataset with cue, trial, and trial_type values masked for non-run system states.
    """
    trial_type_dtype = experiment_data.schema["trial_type"]
    system_state_dtype = experiment_data.schema["system_state"]

    non_run_states = pl.Series(["idle", "rest"]).cast(system_state_dtype)

    # Imploding the state collection into a single list value matches each row against the collection as a whole,
    # rather than pairing the column with it element-wise.
    is_non_run = pl.col("system_state").is_in(non_run_states.implode())

    return experiment_data.with_columns(
        pl.when(is_non_run).then(pl.lit(_CUE_UNDEFINED, dtype=pl.UInt8)).otherwise(pl.col("cue")).alias("cue"),
        pl.when(is_non_run).then(pl.lit(_TRIAL_UNDEFINED, dtype=pl.UInt16)).otherwise(pl.col("trial")).alias("trial"),
        pl.when(is_non_run)
        .then(pl.lit("undefined").cast(trial_type_dtype))
        .otherwise(pl.col("trial_type"))
        .alias("trial_type"),
    )


def clip_to_session_bounds(assembled_data: pl.DataFrame, runtime_data_path: Path) -> pl.DataFrame:
    """Discards the assembled samples acquired before the session started and after its runtime ended.

    Notes:
        The acquisition assets start and stop in sequence around the session, so the head holds the setup period and
        the tail holds the teardown period. The session begins at the first ``system_state`` entry whose code differs
        from the idle code, and later idle spans stay in place because a paused session also returns to idle.

        A session that never leaves idle keeps its head, and a session with no runtime-state entry keeps its tail.

        The water total and the elapsed minutes count from the start of their source logs, which run through setup, so
        both would otherwise carry the setup period into the clipped head. Both are rebased on the first retained
        sample, so they count from the session start while every per-sample increment stays unchanged. The distance
        total needs no rebase, because the wheel stays locked until the session starts, and the frame index keeps its
        original numbering so that it still addresses the recording's frames.

    Args:
        assembled_data: The fully assembled DataFrame, ordered by its session's reference clock.
        runtime_data_path: The path to the session's processed runtime-data directory.

    Returns:
        The DataFrame containing only the samples acquired between the session start and the end of the runtime, with
        its water total and elapsed minutes counted from the session start.
    """
    system_state_data = pl.read_ipc(source=runtime_data_path.joinpath(BehaviorDataFiles.SYSTEM_STATE), memory_map=True)
    runtime_state_data = pl.read_ipc(
        source=runtime_data_path.joinpath(BehaviorDataFiles.RUNTIME_STATE), memory_map=True
    )

    clipped = assembled_data

    session_start_times = system_state_data.filter(pl.col("system_state") != _SYSTEM_STATE_IDLE)["time_us"]
    if session_start_times.len():
        clipped = clipped.filter(pl.col("time_us") >= session_start_times[0])

    if runtime_state_data.height:
        clipped = clipped.filter(pl.col("time_us") <= runtime_state_data["time_us"][-1])

    if not clipped.height:
        return clipped
    if _WATER_COLUMN in clipped.columns:
        clipped = clipped.with_columns(pl.col(_WATER_COLUMN) - pl.col(_WATER_COLUMN).first())
    if _ELAPSED_COLUMN in clipped.columns:
        # Recomputes the minutes from the clock rather than offsetting the rounded column, so the rebase adds no
        # rounding error.
        clipped = clipped.with_columns(
            ((pl.col("time_us") - pl.col("time_us").first()) / _MICROSECONDS_PER_MINUTE)
            .round(2)
            .cast(pl.Float32)
            .alias(_ELAPSED_COLUMN)
        )
    return clipped


def _resolve_corridor_distance(
    reference_time: NDArray[np.uint64],
    encoder_time: NDArray[np.uint64],
    encoder_distance: NDArray[np.float64],
    corridor_onsets: NDArray[np.uint64],
    corridor_starts: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Resolves the distance at each reference time-point in the corridor frame that keys the VR cue, trigger zone, and
    trial feathers.

    Notes:
        Each sample is assigned to the last corridor whose onset precedes it and measured from the encoder distance
        recorded at that onset, the moment at which the acquisition system zeroed its distance tracker. The wheel motion
        between a corridor's end and the next onset therefore never shifts the corridors that follow. Holding each
        sample past its corridor's end at that end keeps the resolved distances monotonic.

    Args:
        reference_time: The reference time vector at which to resolve the distance.
        encoder_time: The timestamps of the encoder's cumulative distance samples.
        encoder_distance: The cumulative distance the encoder recorded at each of those timestamps, in centimeters.
        corridor_onsets: The onset time of each corridor, in ascending order.
        corridor_starts: The corridor-frame distance, in centimeters, at which each corridor starts.

    Returns:
        The corridor-frame distance, in centimeters, at each reference time-point.
    """
    sample_distance: NDArray[np.float64] = interpolate_data(  # type: ignore[assignment]
        source_coordinates=encoder_time,
        source_values=encoder_distance,
        target_coordinates=reference_time,
        is_discrete=False,
    )

    # Reads the encoder distance accumulated by the last sample at or before each onset, which is the value the
    # tracker held when it was zeroed. An onset preceding every encoder sample opens at zero distance.
    onset_indices = np.searchsorted(a=encoder_time, v=corridor_onsets, side="right") - 1
    onset_distances = np.where(onset_indices >= 0, encoder_distance[np.maximum(onset_indices, 0)], 0.0)
    corridor_lengths = np.append(np.diff(corridor_starts), np.inf)

    corridor_indices = np.searchsorted(a=corridor_onsets, v=reference_time, side="right") - 1
    np.clip(a=corridor_indices, a_min=0, a_max=None, out=corridor_indices)

    corridor_distance = np.clip(
        a=sample_distance - onset_distances[corridor_indices], a_min=0.0, a_max=corridor_lengths[corridor_indices]
    )
    return corridor_starts[corridor_indices] + corridor_distance


@njit(cache=True, nogil=True)
def _check_trigger_zones(
    traversed_distance: NDArray[np.float64],
    trigger_zone_starts: NDArray[np.float64],
    trigger_zone_ends: NDArray[np.float64],
) -> NDArray[np.uint8]:
    """Determines which sampled distances fall inside a trigger zone.

    Args:
        traversed_distance: The cumulative distance traveled by the animal during the experiment at each sampling
            time-point.
        trigger_zone_starts: The trigger zone start boundaries, in ascending distance order, for the trials that
            reached their trigger zone.
        trigger_zone_ends: The trigger zone end boundaries, in the same order as the start boundaries.

    Returns:
        Whether each distance-point falls within a trigger zone, encoded as 1 (inside) or 0 (outside).
    """
    distance_value_count = len(traversed_distance)
    trigger_zone_count = len(trigger_zone_starts)
    in_zone: NDArray[np.uint8] = np.zeros(distance_value_count, dtype=np.uint8)

    if not trigger_zone_count:
        return in_zone

    zone_index = 0

    # Relies on the distance and trigger zone data being sorted and monotonically increasing.
    for sample_index in range(distance_value_count):
        evaluated_distance = traversed_distance[sample_index]

        # Moves the zone_index backward if needed (handles slight non-monotonicity in the distance data).
        while zone_index > 0 and trigger_zone_ends[zone_index - 1] >= evaluated_distance:
            zone_index -= 1

        while zone_index < trigger_zone_count:
            if evaluated_distance < trigger_zone_starts[zone_index]:
                break

            if evaluated_distance <= trigger_zone_ends[zone_index]:
                in_zone[sample_index] = 1
                break

            zone_index += 1

    return in_zone
