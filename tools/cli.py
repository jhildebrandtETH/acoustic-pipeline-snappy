"""Command-line options and terminal recovery."""
import argparse
import os
from pathlib import Path

def restore_working_directory():
    """Recover a stale WSL working directory using the shell's absolute PWD."""
    try:
        Path.cwd()
        return
    except FileNotFoundError:
        # A terminal can retain a stale directory handle after a folder was
        # moved or recreated from Windows. Re-enter its current path.
        shell_directory = Path(os.environ.get("PWD", ""))

    if shell_directory.is_absolute():
        try:
            os.chdir(shell_directory)
            Path.cwd()
            print(f"Re-entered terminal working directory: {shell_directory}")
            return
        except OSError:
            pass

    raise SystemExit(
        "The terminal's working directory is no longer available. "
        "Run 'cd /', then cd back into the pipeline repository "
        "and retry the command."
    )



def create_parser():
    parser = argparse.ArgumentParser(
        description="Dispatch OpenFOAM simulations with throughput-oriented parallel scheduling."
    )
    parser.add_argument(
        "--sim-dir",
        type=Path,
        help="Order directory in WSL or on a mounted drive, in a dedicated output folder. Empty orders use the selected propeller. Existing directories are accepted; an existing simulation_order.json requires --resume.",
    )
    parser.add_argument('--cleanup-case', type=Path, metavar='DIRECTORY',
                        help='Preview disk cleanup of a finished OpenFOAM case or an entire study.')
    parser.add_argument('--apply-cleanup', action='store_true',
                        help='Delete the files listed by --cleanup-case.')
    parser.add_argument('--exclude-case', action='append', default=[], metavar='FOLDER',
                        help='Leave this case folder out of study cleanup. May be repeated.')
    parser.add_argument("--rpms", nargs="+", type=int)
    parser.add_argument("--mesh-case", type=Path,
                        help="Simple-geometry input case (system dictionaries and constant/triSurface); run serial snappy and reports without rotor setup. Requires --mesh-only.")
    parser.add_argument("--mesh-native", action="store_true",
                        help="Use locally sourced OpenFOAM tools instead of Docker for --mesh-case.")
    parser.add_argument("--mode", choices=["AMI", "MRF"])
    parser.add_argument(
        "--turbulence",
        choices=["kEpsilon", "kOmegaSST", "DES"],
    )
    parser.add_argument(
        "--field-init",
        default="off",
        choices=["on", "off"],
        help=(
            "off: all cases are independent (maximum throughput). "
            "on: each geometry forms a sequential RPM initialization chain."
        ),
    )
    parser.add_argument("--wall-functions", choices=["yes", "no"],
                        help="Required for new orders: yes uses wall functions; no resolves the viscous sublayer.")
    parser.add_argument("--aerodynamics-only", action="store_true",
                        help="Disable acoustic sampling, solving and propagation; retain aerodynamic results and reports.")
    parser.add_argument("--study", action="store_true")
    parser.add_argument(
        "--ami_dimension_study", "--ami-dimension-study", action="store_true",
        help="Run the 16-case AMI diameter and axial extent study for one propeller and RPM.",
    )
    parser.add_argument("--study-file")
    parser.add_argument("--study-parameter")
    parser.add_argument(
        "--study-values",
        help="Study values separated by '...'. Example: '(8 24 8)...(16 48 16)'",
    )
    parser.add_argument(
        "--total-cores",
        "--cores",
        dest="total_cores",
        type=int,
        help=(
            "Total CPU-core budget for the complete simulation order. "
            "--cores remains accepted as a backward-compatible alias."
        ),
    )
    parser.add_argument(
        "--cores-per-case", "--target-cores", dest="cores_per_case", type=int,
        help="Required for new orders: CPU cores allocated to each case. Remaining cases queue until cores are available.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument('--slurm', action='store_true', help='Coordinate separate Docker OpenFOAM Slurm case jobs.')
    parser.add_argument('--slurm-config', type=Path, help='Cluster JSON settings; saved with the order for resume.')
    parser.add_argument('--status', action='store_true', help='Print the saved local or Slurm case table without launching jobs.')
    parser.add_argument('--watch', action='store_true', help='Continuously watch local or Slurm case progress (implies --status).')
    parser.add_argument(
        "--mesh-only",
        action="store_true",
        help="snappyHexMesh + rotating zone + NCC + checks; stop before solver/acoustics.",
    )
    parser.add_argument(
        "--live-output",
        action="store_true",
        help="Stream full meshing/solver output instead of the dashboard.",
    )
    parser.add_argument("--allow-bad-mesh", action="store_true")
    parser.add_argument(
        "--end-on",
        nargs="+",
        default=["convergence"],
        metavar="MODE_OR_VALUE",
        help="time SECONDS | rev REVOLUTIONS | convergence (default) | force_convergence | residual_convergence. Bare time uses controlDict.cpp.",
    )
    parser.add_argument(
        "--acoustic-surface",
        choices=["permeable", "impermeable"],
        help=("impermeable: propeller surface | permeable: enclosing sphere"),
    )
    parser.add_argument(
        "--acoustic-sphere-diameter",
        default=None,
        type=float,
        help="Permeable sampling diameter in propeller diameters (defaults to the configured refinement diameter).",
    )
    parser.add_argument('--acoustic-sphere-diameters', nargs='+', type=float,
                        help='Record several sphere diameter factors in one CFD run.')
    parser.add_argument('--acoustic-sphere-range', nargs=3, metavar=('START', 'STOP', 'STEP'),
                        help='Inclusive diameter-factor range, e.g. 2.5 1.1 -0.1.')

    return parser
