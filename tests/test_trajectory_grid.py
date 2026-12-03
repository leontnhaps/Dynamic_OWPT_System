import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from common.trajectory_grid import GridSpec, PointWriter, VoltagePeak, lookup_next, read_point_peak


class TrajectoryGridTest(unittest.TestCase):
    def setUp(self):
        self.spec = GridSpec(1, 5, .720, -1, 1, 0, 1)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_inclusive_serpentine_grid_and_phase(self):
        self.assertEqual(self.spec.point_count, 72)
        self.assertEqual(replace(self.spec, point=72).phase_deg, 355)
        self.assertEqual(list(self.spec.poses()), [(-1, 0), (0, 0), (1, 0),
                                                   (1, 1), (0, 1), (-1, 1)])
        for change in (dict(step_deg=7), dict(step_deg=0), dict(point=73),
                       dict(pan_min=2), dict(tilt_max=1.5), dict(period_s=float('nan'))):
            with self.assertRaises(ValueError):
                replace(self.spec, **change)

    def test_publication_retry_and_lookup(self):
        failed = PointWriter(self.root, self.spec, {})
        with self.assertRaises(ValueError):
            failed.finish()
        failed.finish('stopped')
        self.assertEqual(lookup_next(self.root, 72, 1, 0)['status'], 'incomplete_point')
        self.assertEqual(lookup_next(self.root, 1, 0, 0)['status'], 'missing_point')
        with self.assertRaises(ValueError):
            PointWriter(self.root, replace(self.spec, period_s=.800), {})
        run = PointWriter(self.root, self.spec, {})
        run.baseline({'mean_v': 2.1}, [(1, 2.1)])
        for pan, tilt in self.spec.poses():
            run.add(pan, tilt, b'image', {}, {'mean_v': 2}, [(2, 2)])
        with self.assertRaises(FileExistsError):
            run.add(-1, 0, b'duplicate', {}, {'mean_v': 9}, [(3, 9)])
        run.finish()
        self.assertTrue((failed.path / 'aborted.json').is_file())
        with (run.path / 'summary.csv').open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), self.spec.cell_count)
        with self.assertRaises(FileExistsError):
            PointWriter(self.root, self.spec, {})
        observed = lookup_next(self.root, 72, -1, 0)
        self.assertEqual((observed['status'], observed['point']), ('ok', 1))
        self.assertAlmostEqual(observed['net_v'], -.1)
        self.assertEqual(Path(observed['image']).read_bytes(), b'image')
        self.assertEqual(lookup_next(self.root, 72, 2, 0)['status'], 'out_of_view')
        Path(observed['image']).unlink()
        self.assertEqual(lookup_next(self.root, 72, -1, 0)['status'], 'missing_cell')

    def test_peak_uses_mean_on_first_equal_maximum_and_only_saved_cells(self):
        run = PointWriter(self.root, self.spec, {})
        run.baseline({'mean_v': 2.0}, [(1, 2.0)])
        self.assertIsNone(run.peak)
        for (pan, tilt), voltage in zip(self.spec.poses(), [1, 1.75, 1.75, 1.5, 1, .5]):
            run.add(pan, tilt, b'image', {}, {'mean_v': voltage}, [(2, voltage)])
        peak = VoltagePeak(0, 0, 1.75, -.25)
        with self.assertRaises(FileExistsError):
            run.add(0, 0, b'image', {}, {'mean_v': 9}, [(3, 9)])
        self.assertEqual(run.peak, peak)
        run.finish()
        self.assertEqual(read_point_peak(self.root, 1), peak)
