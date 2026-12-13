from pathlib import Path

from sollertia_shared_assets import SessionData

from .two_photon import locate_two_photon_data as locate_two_photon_data
from .video_dataset import (
    assemble_video_dataset as assemble_video_dataset,
    resolve_slowest_camera_clock as resolve_slowest_camera_clock,
)
from ..shared_assets import (
    detect_recorded_imaging as detect_recorded_imaging,
    multi_recording_dataset_name as multi_recording_dataset_name,
)
from .runtime_dataset import (
    clip_to_session_bounds as clip_to_session_bounds,
    assemble_runtime_dataset as assemble_runtime_dataset,
    mask_non_run_experiment_data as mask_non_run_experiment_data,
)
from .behavior_dataset import assemble_behavior_dataset as assemble_behavior_dataset
from .two_photon_dataset import assemble_cindra_dataset as assemble_cindra_dataset

def assemble_experiment_dataset(source_session_path: Path, output_path: Path, dataset_name: str) -> None: ...
def _assemble_behavior_experiment_dataset(session: SessionData, output_path: Path) -> None: ...
