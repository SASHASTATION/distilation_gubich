"""Submission must retain ignored artifacts and work with relocated saved paths."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from traffic_distillation.config import resolve_saved_path
from traffic_distillation.submission import package, verify


class SubmissionTests(unittest.TestCase):
    def test_archive_keeps_results_weights_and_submodule_sources(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / 'source'
            keep = ['results/study/runs/report.json', 'checkpoints/best.pt',
                    'results/video/comparison.mp4', 'third_party/example/LICENSE', 'README.md']
            omit = ['.git/config', '.venv/bin/python', 'src/__pycache__/x.pyc',
                    '.env', 'third_party/example/.git', '.DS_Store']
            for name in keep + omit:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            archive = package(root, Path(temporary) / 'submission.zip')
            self.assertEqual(set(verify(archive)['files']), set(keep))
            self.assertTrue(archive.with_suffix('.zip.sha256').exists())
            with self.assertRaises(FileExistsError):
                package(root, archive)
            with self.assertRaises(ValueError):
                package(root, root / 'recursive.zip')
            with zipfile.ZipFile(archive, 'a') as stream:
                stream.writestr('traffic-distillation/unexpected.txt', 'bad')
            with self.assertRaises(ValueError):
                verify(archive)

    def test_saved_paths_use_local_copy_without_rewriting_manifest(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            local = root / 'results/case/experiment.toml'
            local.parent.mkdir(parents=True)
            local.touch()
            original = '/old/mac/traffic-distillation/results/case/experiment.toml'
            with patch('traffic_distillation.config.REPOSITORY_ROOT', root):
                self.assertEqual(resolve_saved_path(original), local)
                self.assertEqual(resolve_saved_path('results/case/experiment.toml'), local)
                self.assertEqual(resolve_saved_path('/elsewhere/not_found'), Path('/elsewhere/not_found'))


if __name__ == '__main__':
    unittest.main()
