import csv
import json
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

    def test_center_quarter_inclusive_geometry(self):
        spec = replace(self.spec, voltage_mode='center_quarter', pan_min=0, pan_max=19,
                       tilt_min=-10, tilt_max=9)
        self.assertEqual(spec.voltage_bounds, (7, 11, -3, 1))
        self.assertEqual(spec.voltage_cell_count, 25)
        self.assertEqual(sum(spec.measures_voltage(*pose) for pose in spec.poses()), 25)
        self.assertEqual(replace(spec, pan_max=20, tilt_max=10).voltage_bounds, (8, 12, -2, 2))
        self.assertEqual(replace(spec, pan_max=5, tilt_max=-10).voltage_bounds, (2, 3, -10, -10))
        self.assertEqual(self.spec.voltage_cell_count, self.spec.cell_count)
        with self.assertRaises(ValueError):
            replace(spec, voltage_mode='unknown')

    def test_center_third_inclusive_geometry(self):
        for grid, bounds, count in (
                ((0, 19, -10, 9), (6, 12, -4, 2), 49),
                ((22, 46, -5, 14), (30, 37, 1, 7), 56),
                ((-2, -2, 0, 1), (-2, -2, 0, 0), 1)):
            with self.subTest(grid=grid):
                p0, p1, t0, t1 = grid
                spec = replace(self.spec, voltage_mode='center_third', pan_min=p0, pan_max=p1,
                               tilt_min=t0, tilt_max=t1)
                self.assertEqual(spec.voltage_bounds, bounds)
                self.assertEqual(spec.voltage_cell_count, count)
                self.assertEqual(sum(spec.measures_voltage(*pose) for pose in spec.poses()), count)

    def test_legacy_quarter_cells_preserve_off_photos_and_only_measured_voltage(self):
        spec = replace(self.spec, voltage_mode='center_quarter', pan_min=-2, pan_max=2)
        run = PointWriter(self.root, spec, {})
        run.baseline({'mean_v': 2.0}, [(1, 2.0)])
        off_image = {'laser_gpio_level': 0}
        with self.assertRaises(ValueError):
            run.add_photo(0, 0, b'wrong method', off_image)
        with self.assertRaises(ValueError):
            run.add_photo(-1, 0, b'wrong light', {'laser_gpio_level': 1})
        with self.assertRaises(ValueError):
            run.add(-1, 0, b'wrong method', off_image, {'mean_v': 2.5}, [(2, 2.5)])
        for pan, tilt in spec.poses():
            if spec.measures_voltage(pan, tilt):
                run.add(pan, tilt, b'center photo', off_image, {'mean_v': 1.5}, [(2, 1.5)])
            else:
                run.add_photo(pan, tilt, b'outer photo', off_image)
        run.finish()
        self.assertEqual((run.saved, run.measured), (10, 1))
        self.assertEqual(read_point_peak(self.root, 1), VoltagePeak(0, 0, 1.5, -.5))
        with (run.path / 'summary.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(sum(row['on_v'] == '' and row['net_v'] == '' for row in rows), 9)
        self.assertTrue(replace(spec, voltage_mode='center_third').measures_voltage(-1, 0))
        outer = lookup_next(self.root, 72, -1, 0)
        self.assertEqual(outer['status'], 'photo_only')
        self.assertIs(outer['voltage_measured'], False)
        self.assertIsNone(outer['net_v'])
        self.assertFalse(Path(outer['image']).with_name('voltage.csv').exists())
        self.assertEqual(Path(outer['image']).read_bytes(), b'outer photo')
        central = lookup_next(self.root, 72, 0, 0)
        self.assertEqual(central['status'], 'ok')
        self.assertIs(central['image_laser_on'], False)
        self.assertEqual(central['net_v'], -.5)
        Path(central['image']).with_name('voltage.csv').unlink()
        self.assertEqual(lookup_next(self.root, 72, 0, 0)['status'], 'missing_cell')
        path = Path(outer['image']).with_name('metadata.json')
        saved = json.loads(path.read_text(encoding='utf-8'))
        saved.pop('voltage_measured')
        path.write_text(json.dumps(saved), encoding='utf-8')
        self.assertEqual(lookup_next(self.root, 72, -1, 0)['status'], 'missing_cell')
        self.assertEqual(lookup_next(self.root, 72, -3, 0)['status'], 'out_of_view')

    def test_legacy_full_manifest_metadata_and_summary(self):
        spec = replace(self.spec, pan_max=-1, tilt_max=0)
        run = PointWriter(self.root, spec, {})
        run.baseline({'mean_v': 1}, [(1, 1)])
        run.add(-1, 0, b'old image', {'laser_gpio_level': 1}, {'mean_v': 2}, [(2, 2)])
        run.finish()
        path = run.path / 'manifest.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['spec'].pop('voltage_mode')
        path.write_text(json.dumps(data), encoding='utf-8')
        path = run.path / 'pan-1_tilt0' / 'metadata.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        for k in ('voltage_measured', 'image_laser_on'):
            data.pop(k)
        path.write_text(json.dumps(data), encoding='utf-8')
        (run.path / 'summary.csv').write_text('pan_deg,tilt_deg,on_v,net_v\n-1,0,2,1\n',
                                               encoding='utf-8')
        self.assertEqual(lookup_next(self.root, 72, -1, 0)['status'], 'ok')
        self.assertEqual(read_point_peak(self.root, 1), VoltagePeak(-1, 0, 2, 1))
