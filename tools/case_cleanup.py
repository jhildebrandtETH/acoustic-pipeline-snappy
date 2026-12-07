"""Compact OpenFOAM cases while retaining restart and acoustic results."""

from dataclasses import dataclass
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


def _order_cases(order_directory):
    order_file = order_directory / "simulation_order.json"
    if not order_file.is_file():
        return None
    order = json.loads(order_file.read_text(encoding="utf-8"))
    cases = {}
    for entry in order["cases"]:
        name = entry["folder"]
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError(f"Invalid case folder in {order_file}: {name!r}")
        cases[order_directory / name] = entry
    return cases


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


@dataclass
class _CleanupPlan:
    case: Path
    latest: Path
    older: list[Path]
    mesh_sources: list[Path]
    acoustic_targets: list[Path]
    reclaimable: int


def _plan_case(case, registered_cases):
    if registered_cases is not None:
        if case not in registered_cases:
            raise ValueError("Case is absent from simulation_order.json.")
        entry = registered_cases[case]
        job = entry.get("slurm_job")
        if entry["status"] != "postprocessing_done" or (job and not job.get("terminal")):
            detail = f"Pipeline status is {entry['status']!r}"
            if job and not job.get("terminal"):
                detail += f"; Slurm job {job.get('id', '?')} is {job.get('state', 'unconfirmed')}"
            raise ValueError(f"Case has unfinished pipeline or Slurm work. {detail}.")
    if not _local_directory(case) or not (case / "system/controlDict").is_file():
        raise ValueError("Expected an OpenFOAM case directory with system/controlDict.")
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
    return _CleanupPlan(case, latest, older, mesh_sources, acoustic_targets, reclaimable)


def _print_plan(plan):
    print(f"Case: {plan.case}")
    print(f"Keep restart timestep: {plan.latest.name}")
    print("Keep initial fields, mesh, settings, reports, spectra, and propagated observer traces.")
    if plan.mesh_sources:
        print(f"Copy {len(plan.mesh_sources)} inherited mesh files into {plan.latest.name}/polyMesh.")
    if plan.older:
        print(f"Delete {len(plan.older)} older CFD timesteps ({plan.older[0].name} to {plan.older[-1].name}).")
    for target in plan.acoustic_targets:
        print(f"Delete {target.relative_to(plan.case)}")
    print(f"Estimated data removed: {plan.reclaimable / 1024**3:.2f} GiB ({plan.reclaimable:,} bytes).")


def cleanup_case(case_directory, *, apply=False, order_directory=None, exclude_cases=()):
    """Preview or apply cleanup for a case or every case in a study."""
    target = safe_path(case_directory)
    if not target.is_dir():
        raise ValueError(f"Directory does not exist: {target}")
    study = (target / "simulation_order.json").is_file() or not (target / "system/controlDict").is_file()
    if exclude_cases and not study:
        raise ValueError("--exclude-case requires a study directory.")
    root = target if study else target.parent
    if order_directory is not None and safe_path(order_directory) != root:
        raise ValueError(f"The order directory for this cleanup must be {root}.")

    with order_lock(root):
        registered_cases = _order_cases(root)
        if not study:
            cases = [target]
        elif registered_cases is not None:
            cases = sorted(registered_cases)
        else:
            cases = sorted(path for path in root.iterdir() if (path / "system/controlDict").is_file())
        if not cases:
            raise ValueError(f"No OpenFOAM case directories found in {root}.")
        if exclude_cases:
            excluded = set(exclude_cases)
            unknown = excluded - {case.name for case in cases}
            if unknown:
                raise ValueError(f"Unknown case folders to exclude: {', '.join(sorted(unknown))}")
            cases = [case for case in cases if case.name not in excluded]
            if not cases:
                raise ValueError("All cases were excluded from cleanup.")
            for name in sorted(excluded):
                print(f"Excluded case: {root / name}")

        plans = []
        blocked = []
        for case in cases:
            try:
                plans.append(_plan_case(case, registered_cases))
            except (ValueError, OSError) as error:
                blocked.append(f"{case}: {error}")
        for plan in plans:
            _print_plan(plan)
        if blocked:
            raise ValueError("Cleanup blocked before deleting any files:\n" + "\n".join(blocked))
        if study:
            total = sum(plan.reclaimable for plan in plans)
            print(f"Estimated study total for {len(plans)} cases: {total / 1024**3:.2f} GiB ({total:,} bytes).")
        if not apply:
            print("Preview only. Add --apply-cleanup to delete these files.")
            return

        for plan in plans:
            _copy_restart_mesh(plan.mesh_sources, plan.latest / "polyMesh")
            for path in plan.older + plan.acoustic_targets:
                shutil.rmtree(path)
        print("Cleanup complete.")
