"""Compact a finished OpenFOAM case while retaining restart and acoustic results."""

from decimal import Decimal
import json
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

from tools.openfoam import _numeric_time_directories, _openfoam_field_health_error
from tools.order_files import order_lock
from tools.snappy_pipeline import safe_path


SURFACE_OUTPUT = re.compile(
    r"writePatchFields|writePermeableSurfaceFields(?:_referenceGeometry)?|write_sphere_\w+"
)
ACOUSTIC_CACHES = ("writePermeableSurfaceFields_referenceGeometry", "writePatchFields_impermeable")


def _local_directory(path):
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Expected a real case directory, found a link: {path}")
    return path.is_dir()


def _check_order(case, order_directory):
    order_file = order_directory / "simulation_order.json"
    if not order_file.is_file():
        return
    order = json.loads(order_file.read_text(encoding="utf-8"))
    for entry in order["cases"]:
        if (order_directory / entry["folder"]).resolve() != case:
            continue
        if entry["status"] != "postprocessing_done" or (
            entry.get("slurm_job") and not entry["slurm_job"].get("terminal")
        ):
            raise ValueError(f"{case.name} has unfinished pipeline or Slurm work.")
        return
    raise ValueError(f"{case} is not a case in {order_file}.")


def _check_acoustic_results(report):
    """Require a readable numerical observer record before removing source fields."""
    import numpy as np

    status_path = report / "acoustic-status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    if status and status.get("status") != "complete":
        raise ValueError(f"Finish acoustic postprocessing before cleanup: {report}")
    observers = report / "acoustic-observers.npz"
    count = status.get("observer_count", 1)
    archive = observers if count > 1 or observers.is_file() else report / "acoustic-pressure.npz"
    try:
        with np.load(archive, allow_pickle=False) as data:
            pressure = np.atleast_2d(data["pressure_pa"])
            frequency = float(data["sampling_frequency_hz"])
            if (pressure.ndim != 2 or pressure.shape[0] < count or pressure.shape[1] < 8
                    or not np.isfinite(pressure).all() or not np.isfinite(frequency) or frequency <= 0):
                raise ValueError("invalid observer pressure data or sampling frequency")
    except (BadZipFile, EOFError, KeyError, OSError, ValueError) as error:
        raise ValueError(f"A readable observer archive is required before cleanup: {archive} ({error})") from error


def _restart_checkpoint(case, latest, older_times):
    initial = case / "0"
    if not _local_directory(initial) or not (case / "system/controlDict").is_file():
        raise ValueError("Expected a solved OpenFOAM case with 0/ and system/controlDict.")
    fields = {"U", "p", "phi", "nut", "k"}
    turbulence_fields = {
        name for name in ("epsilon", "omega")
        if (initial / name).is_file() or (initial / f"{name}.gz").is_file()
    }
    if not turbulence_fields:
        raise ValueError("Expected initial epsilon or omega for a supported turbulence model.")
    for name in sorted(fields | turbulence_fields):
        error = _openfoam_field_health_error(latest / name)
        if error:
            raise ValueError(f"Latest timestep {latest.name}/{name}: {error}.")

    # OpenFOAM can reuse mesh files from earlier times if the last write only
    # contains fields or moving points. Keep the last instance of each mesh file.
    mesh_files = {}
    for mesh_time in (case / "constant", initial, *older_times, latest):
        mesh_dir = mesh_time / "polyMesh"
        if _local_directory(mesh_dir):
            for entry in sorted(mesh_dir.iterdir(), key=lambda path: path.suffix != ".gz"):
                if entry.is_file():
                    mesh_files[entry.name.removesuffix(".gz")] = entry
    if {"points", "faces", "boundary", "owner", "neighbour"} - mesh_files.keys():
        raise ValueError("The restart mesh is incomplete.")
    return [source for source in mesh_files.values() if source.parent.parent in older_times]


def _acoustic_cleanup_targets(case):
    post = case / "postProcessing"
    writers = []
    if _local_directory(post):
        writers = [path for path in sorted(post.iterdir())
                   if SURFACE_OUTPUT.fullmatch(path.name) and _local_directory(path)]
    targets = list(writers)
    study = case / "acoustic-study"
    recorded = []
    views = []
    if _local_directory(study):
        for source in ("recorded", "volume"):
            output = study / source
            if not _local_directory(output):
                continue
            for sphere in sorted(output.glob("sphere_*")):
                if _local_directory(sphere) and _local_directory(sphere / case.name):
                    views.append(sphere / case.name)
                    if source == "recorded":
                        recorded.append(sphere / case.name)

    if writers:
        _check_acoustic_results(case / "report")
        manifest = case / "acoustic-surfaces.json"
        if manifest.is_file():
            from tools.acoustic_study import sphere_key
            for item in json.loads(manifest.read_text(encoding="utf-8"))["surfaces"]:
                view = study / "recorded" / sphere_key(item["factor"]) / case.name
                if view not in recorded:
                    raise ValueError(f"Finish processing the recorded sphere before cleanup: {view}")
                _check_acoustic_results(view / "report")

    for view in (case, *views):
        cache = view / ".cache"
        if _local_directory(cache):
            binary = [cache / name for name in ACOUSTIC_CACHES if _local_directory(cache / name)]
            if binary:
                _check_acoustic_results(view / "report")
                targets.extend(binary)
    foamacoustics = case / ".foamacoustics"
    if _local_directory(foamacoustics) and _local_directory(foamacoustics / "sampled"):
        targets.append(foamacoustics / "sampled")
    return targets


def _size(directory):
    size = 0
    for root, folders, files in directory.walk():
        folders[:] = [name for name in folders if not (root / name).is_junction()]
        size += sum((root / name).lstat().st_size for name in files)
    return size


def _copy_restart_mesh(sources, destination):
    if not sources:
        return
    destination.mkdir(exist_ok=True)
    for source in sources:
        with NamedTemporaryFile(dir=destination, delete=False) as temporary:
            staged = Path(temporary.name)
        try:
            shutil.copy2(source, staged)
            staged.replace(destination / source.name)
        finally:
            staged.unlink(missing_ok=True)


def cleanup_case(case_directory, *, apply=False, order_directory=None):
    """Preview or remove old CFD fields and raw FW-H inputs for one case."""
    case = safe_path(case_directory)
    if not case.is_dir():
        raise ValueError(f"Case directory does not exist: {case}")
    order_directory = safe_path(order_directory) if order_directory else case.parent
    if order_directory != case.parent:
        raise ValueError(f"The order directory must be the parent of the case: {case.parent}")

    with order_lock(order_directory):
        _check_order(case, order_directory)
        if any(case.glob("processor*")):
            raise ValueError("Finish reconstruction and processor cleanup before compacting this case.")
        times = [case / name for name in sorted(_numeric_time_directories(case), key=Decimal)]
        if not times:
            raise ValueError("No positive OpenFOAM timestep was found.")
        for time in times:
            _local_directory(time)
        latest, older = times[-1], times[:-1]
        mesh_sources = _restart_checkpoint(case, latest, older)
        acoustic_targets = _acoustic_cleanup_targets(case)
        reclaimable = sum(map(_size, older + acoustic_targets))
        reclaimable -= sum(path.stat().st_size for path in mesh_sources)

        print(f"Case: {case}")
        print(f"Keep restart timestep: {latest.name}")
        print("Keep initial fields, mesh, settings, reports, spectra, and propagated observer traces.")
        if mesh_sources:
            print(f"Copy {len(mesh_sources)} inherited mesh files into {latest.name}/polyMesh.")
        if older:
            print(f"Delete {len(older)} older CFD timesteps ({older[0].name} to {older[-1].name}).")
        for target in acoustic_targets:
            print(f"Delete {target.relative_to(case)}")
        print(f"Estimated data removed: {reclaimable / 1024**3:.2f} GiB ({reclaimable:,} bytes).")

        if apply:
            _copy_restart_mesh(mesh_sources, latest / "polyMesh")
            for target in older + acoustic_targets:
                shutil.rmtree(target)
            print("Cleanup complete.")
        else:
            print("Preview only. Add --apply-cleanup to delete these files.")
