import gzip
import io
import json
import shutil
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.case_cleanup import cleanup_case
from tools.openfoam import get_safe_timestep


class CaseCleanupTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.case = Path(temporary.name) / "case"
        (self.case / "0").mkdir(parents=True)
        (self.case / "0/omega").touch()
        (self.case / "system").mkdir()
        (self.case / "system/controlDict").touch()
        mesh = self.case / "constant/polyMesh"
        mesh.mkdir(parents=True)
        for name in ("points", "faces", "boundary", "owner", "neighbour"):
            (mesh / name).write_text("initial mesh")
        self.old = self.case / "0.1"
        (self.old / "polyMesh").mkdir(parents=True)
        (self.old / "polyMesh/points").write_text("moved mesh")
        self.latest = self.case / "0.299983862123456"
        self.latest.mkdir()
        for name in ("U", "p", "phi", "nut", "k", "omega"):
            with gzip.open(self.latest / f"{name}.gz", "wt") as stream:
                stream.write("FoamFile { class volScalarField; }\n"
                             "dimensions []; internalField uniform 0; boundaryField {}")
        self.samples = self.case / "postProcessing/writePatchFields"
        self.samples.mkdir(parents=True)
        (self.samples / "sample.vtk").touch()
        self.report = self.case / "report"
        self.report.mkdir()
        self.archive = self.report / "acoustic-observers.npz"
        np.savez(self.archive, pressure_pa=np.ones((2, 20)), sampling_frequency_hz=65536)
        self.status = self.report / "acoustic-status.json"
        self.status.write_text(json.dumps(dict(status="complete", observer_count=2)))
        (self.report / "acoustic-tonal-simulated.csv").touch()
        lock = patch("tools.case_cleanup.order_lock", side_effect=nullcontext)
        lock.start()
        self.addCleanup(lock.stop)

    def test_preview_and_cleanup_retain_restart_and_observer_results(self):
        volume_cache = self.case / ".foamacoustics/sampled"
        volume_cache.mkdir(parents=True)
        patch_cache = self.case / ".cache/writePatchFields_impermeable"
        patch_cache.mkdir(parents=True)
        force = self.case / "postProcessing/forcesBlades/merged_force.dat"
        force.parent.mkdir()
        force.touch()
        with redirect_stdout(io.StringIO()):
            cleanup_case(self.case)
            self.assertTrue(self.old.is_dir())
            self.assertFalse((self.latest / "polyMesh").exists())
            cleanup_case(self.case, apply=True)
            cleanup_case(self.case, apply=True)
        for path in (self.old, self.samples, volume_cache, patch_cache):
            self.assertFalse(path.exists())
        self.assertEqual((self.latest / "polyMesh/points").read_text(), "moved mesh")
        self.assertEqual(get_safe_timestep(self.case, as_name=True), self.latest.name)
        for path in (force, self.archive, self.report / "acoustic-tonal-simulated.csv", self.case / "0"):
            self.assertTrue(path.exists())

    def test_refuses_incomplete_acoustics_and_checkpoint(self):
        self.archive.rename(self.archive.with_name("acoustic-pressure.npz"))
        with self.assertRaisesRegex(ValueError, "readable observer archive"):
            cleanup_case(self.case, apply=True)
        (self.latest / "p.gz").unlink()
        with self.assertRaisesRegex(ValueError, "missing field"):
            cleanup_case(self.case, apply=True)
        self.assertTrue(self.old.is_dir())
        self.assertTrue(self.samples.is_dir())

    def test_requires_saved_observer_data_for_each_recorded_sphere(self):
        writer = self.case / "postProcessing/write_sphere_2p1D"
        writer.mkdir()
        (self.case / "acoustic-surfaces.json").write_text(json.dumps({
            "surfaces": [{"factor": 2.1, "writer": writer.name}]
        }))
        with self.assertRaisesRegex(ValueError, "Finish processing the recorded sphere"):
            cleanup_case(self.case, apply=True)
        self.assertTrue(writer.is_dir())

        study_report = self.case / "acoustic-study/recorded/sphere_2p1D/case/report"
        study_report.mkdir(parents=True)
        study_archive = study_report / "acoustic-pressure.npz"
        np.savez(study_archive, pressure_pa=np.ones(20), sampling_frequency_hz=65536)
        with redirect_stdout(io.StringIO()):
            cleanup_case(self.case, apply=True)
        self.assertFalse(writer.exists())
        self.assertTrue(study_archive.is_file())

    def test_refuses_outstanding_slurm_job(self):
        (self.case.parent / "simulation_order.json").write_text(json.dumps({"cases": [
            {"folder": self.case.name, "status": "postprocessing_done", "slurm_job": {"id": "123"}}
        ]}))
        with self.assertRaisesRegex(ValueError, "unfinished pipeline or Slurm"):
            cleanup_case(self.case, apply=True)
        self.assertTrue(self.old.is_dir())

    def test_study_without_manifest_discovers_case_directories(self):
        with redirect_stdout(io.StringIO()) as output:
            cleanup_case(self.case.parent)
        self.assertIn("Estimated study total for 1 cases", output.getvalue())
        self.assertTrue(self.old.is_dir())

    def test_study_preview_and_apply_to_all_registered_cases(self):
        root = self.case.parent
        second = root / "second-case"
        shutil.copytree(self.case, second)
        (root / "simulation_order.json").write_text(json.dumps({"cases": [
            {"folder": case.name, "status": "postprocessing_done"} for case in (self.case, second)
        ]}))
        with redirect_stdout(io.StringIO()) as output:
            cleanup_case(root)
            self.assertTrue(self.old.is_dir())
            self.assertTrue((second / self.old.name).is_dir())
            cleanup_case(root, apply=True)
        self.assertIn("Estimated study total for 2 cases", output.getvalue())
        for case in (self.case, second):
            self.assertFalse((case / self.old.name).exists())
            self.assertFalse((case / self.samples.relative_to(self.case)).exists())
            self.assertTrue((case / self.latest.name / "U.gz").is_file())
            self.assertTrue((case / self.archive.relative_to(self.case)).is_file())

    def test_unfinished_case_blocks_deletion_across_study(self):
        root = self.case.parent
        unfinished = root / "queued-case"
        shutil.copytree(self.case, unfinished)
        (root / "simulation_order.json").write_text(json.dumps({"cases": [
            {"folder": self.case.name, "status": "postprocessing_done"},
            {"folder": unfinished.name, "status": "pending"},
        ]}))
        with self.assertRaisesRegex(ValueError, "queued-case.*unfinished"):
            cleanup_case(root, apply=True)
        self.assertTrue(self.old.is_dir())
        self.assertTrue(self.samples.is_dir())
        with self.assertRaisesRegex(ValueError, "Unknown case folders"):
            cleanup_case(root, apply=True, exclude_cases=("wrong-folder",))
        with redirect_stdout(io.StringIO()) as output:
            cleanup_case(root, apply=True, exclude_cases=(unfinished.name,))
        self.assertIn("Excluded case:", output.getvalue())
        self.assertFalse(self.old.exists())
        self.assertTrue((unfinished / self.old.name).is_dir())
