#!/bin/bash
#SBATCH --job-name=te-refinement
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=7-00:00:00
#SBATCH --output=te-refinement-%j.log

set -eo pipefail

repo_dir=${PIPELINE_DIR:-$HOME/projects/acoustic-pipeline-snappy}
order_dir=${TE_ORDER_DIR:-$HOME/run/trailing_edge_refinement}
reference_dir=${TE_REFERENCE_DIR:-$HOME/run/ami_dimension_study}
cd "$repo_dir"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate of_pipeline_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

case ${1:-} in
    --resume) exec python -u main.py --sim-dir "$order_dir" --slurm --resume ;;
    '') ;;
    *) printf 'Usage: sbatch trailing-edge-refinement.sbatch [--resume]\n' >&2; exit 2 ;;
esac

python -u - "$order_dir" "$reference_dir" <<'PY'
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from tools import save_simulation_order, update_parameter
from tools.cli import create_parser
from tools.order_files import order_lock, require_new_order
from tools.orders import prepare_simulation_order
from tools.snappy_features import load_settings, read_obj_lines


root, reference = (Path(argument).expanduser().resolve() for argument in sys.argv[1:])
repo = Path.cwd()
matrix = {
    "baseline": ("enabled", False),
    "L6_0p5mm": ("teLevel", 6),
    "L7_0p5mm": ("teLevel", 7),
    "L8_0p5mm": ("teLevel", 8),
    "L7_1p5mm": ("teRefinementThickness", 0.0015),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def stage_input(variable, destination, reference_file):
    supplied = os.environ.get(variable)
    source = Path(supplied).expanduser().resolve() if supplied else destination
    if not supplied and not source.is_file():
        source = reference_file
    if not source.is_file():
        raise SystemExit(f"Missing input: {source}. Set {variable} or place {destination.name} in {destination.parent}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        if destination.exists() and source.read_bytes() != destination.read_bytes():
            raise SystemExit(f"Conflicting input already exists: {destination}")
        if not destination.exists():
            shutil.copy2(source, destination)


with order_lock(root):
    require_new_order(root)
    stl = root / "STL/10x7E.stl"
    curve = root / "FEATURES/10x7E_te.obj"
    stage_input("TE_STL", stl, reference / "STL" / stl.name)
    stage_input("TE_OBJ", curve, reference / "FEATURES" / curve.name)

    config_path = os.environ.get("TE_SLURM_CONFIG")
    if config_path:
        slurm = read_json(Path(config_path).expanduser())
    elif (reference / "slurm.json").is_file():
        slurm = read_json(reference / "slurm.json")
    else:
        slurm = read_json(reference / "simulation_order.json")["slurm"]
    slurm["python"] = sys.executable
    if os.environ.get("TE_CASE_TIME"):
        slurm["time"] = os.environ["TE_CASE_TIME"]

    # Create and validate the regular pipeline order in staging. Publish it only
    # after every case has its own study override and the common inputs exist.
    with TemporaryDirectory(prefix=".te-order-", dir=root) as temporary:
        scratch = Path(temporary)
        (scratch / "STL").mkdir()
        shutil.copy2(stl, scratch / "STL" / stl.name)
        config = scratch / "slurm.json"
        write_json(config, slurm)

        snapshot = scratch / "preparation-inputs"
        shutil.copytree(repo / "Parameters", snapshot / "Parameters")
        shutil.copytree(repo / "CoreTemplates", snapshot / "CoreTemplates")
        parameters = snapshot / "Parameters"
        geometry_file = parameters / "snappyGeometry.json"
        geometry = read_json(geometry_file)
        geometry.setdefault("domainAndCylinderSizingDiameter", geometry["refinementSphereDiameter"])
        geometry["refinementSphereDiameter"] = 2.1
        write_json(geometry_file, geometry)
        read_obj_lines(curve.read_bytes(), geometry["scale"], str(curve))
        if not update_parameter(parameters / "blockMeshDict.cpp", "blocks_resolution", "(18 54 18)", quiet=True):
            raise SystemExit("Cannot set the background block resolution in the preparation snapshot.")

        features_file = parameters / "snappyFeatures.json"
        settings = read_json(features_file)
        settings.update(enabled=True, groups=["te"], teLevel=7, teRefinementThickness=0.0005)
        write_json(features_file, settings)
        load_settings(features_file)

        parser = create_parser()
        args = parser.parse_args([
            "--sim-dir", str(scratch), "--rpms", "4000", "--mode", "AMI",
            "--turbulence", "kOmegaSST", "--wall-functions", "yes", "--field-init", "off",
            "--total-cores", "64", "--cores-per-case", "12", "--end-on", "rev", "20",
            "--acoustic-surface", "permeable", "--acoustic-sphere-diameter", "2.1",
            "--slurm", "--slurm-config", str(config),
            "--study", "--study-file", "snappyFeatures.json", "--study-parameter", "teLevel",
            "--study-values", "...".join(matrix),
        ])
        _, _, _, _, order = prepare_simulation_order(args, parser)
        for case in order["cases"]:
            label = case["study_value"]
            parameter, value = matrix[label]
            case.update(folder=f"10x7E_4000RPM_AMI_te_{label}",
                        study_parameter=parameter, study_value=json.dumps(value))

        # The snapshot stays inside the order and is read by all Slurm workers.
        destination = root / f"preparation-inputs-{scratch.name.removeprefix('.te-order-')}"
        snapshot.rename(destination)
        order["preparation_snapshot"] = destination.name
        save_simulation_order(root, order)
        print(f"Study ready at {root}. Case allocation: 12 cores each, 64-core budget.")
PY

exec python -u main.py --sim-dir "$order_dir" --slurm --resume
