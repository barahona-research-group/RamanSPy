from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ramanspy.datasets import rruff


class TestRRUFF(TestCase):
    def test_close_each_spectrum_before_opening_the_next(self):
        handles = []

        def open_spectrum(path, *args):
            self.assertTrue(all(handle.closed for handle in handles))
            handle = open(path, *args)
            handles.append(handle)
            return handle

        with TemporaryDirectory() as folder:
            for name in ('first', 'second'):
                Path(folder, name + '.txt').write_text(f'##NAMES={name}\n100,2\n')
            with patch('ramanspy.datasets.open', open_spectrum):
                spectra, metadata = rruff(folder, download=False)

        self.assertTrue(all(handle.closed for handle in handles))
        self.assertCountEqual([item['##NAMES'] for item in metadata], ['first', 'second'])
        self.assertEqual([s.spectral_data.tolist() for s in spectra], [[2.0], [2.0]])
