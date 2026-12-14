"""Self-contained submission ZIP with per-file hashes, without changing artifacts."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile

from traffic_distillation.config import REPOSITORY_ROOT


EXCLUDED_DIRS = {'.git', '.venv', '__pycache__', '.pytest_cache', '.cache',
                 '.mypy_cache', '.ruff_cache', '.codex', '.agents'}
MANIFEST = 'SUBMISSION_MANIFEST.json'


def files_to_package(root):
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS
                         and not d.endswith('.egg-info')
                         and not (Path(directory) == root and d in {'build', 'dist'})
                         and not (Path(directory) / d).is_symlink())
        for name in sorted(names):
            path = Path(directory) / name
            if (name in {'.git', '.DS_Store', '.env', MANIFEST} or name.startswith('.env.')
                    or name.endswith(('.pyc', '.pyo')) or path.is_symlink()):
                continue
            yield path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def package(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.is_relative_to(root):
        raise ValueError('Place the archive outside the source directory')
    if destination.exists():
        raise FileExistsError(f'Archive already exists: {destination}; choose a new --output')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.zip.tmp')
    if temporary.exists():
        raise FileExistsError(f'Incomplete archive exists: {temporary}; choose a new --output')
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root,
                              capture_output=True, text=True).stdout.strip() or None
    entries = {}
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        for path in files_to_package(root):
            relative = path.relative_to(root).as_posix()
            digest, size = hashlib.sha256(), 0
            with path.open('rb') as source, archive.open('traffic-distillation/' + relative,
                                                       'w', force_zip64=True) as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    target.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            entries[relative] = dict(bytes=size, sha256=digest.hexdigest())
            if len(entries) % 500 == 0:
                print(f'Packaged {len(entries)} files...', flush=True)
        manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                        base_git_revision=revision, includes_working_tree=True,
                        note='Includes all regular result/checkpoint files; excludes Git metadata, environments, caches, secrets and symlinks.',
                        files=entries)
        archive.writestr('traffic-distillation/' + MANIFEST,
                         json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(destination)
    checksum = file_hash(destination)
    destination.with_suffix('.zip.sha256').write_text(f'{checksum}  {destination.name}\n')
    print(f'Archive: {destination}\nFiles: {len(entries)}\nSHA-256: {checksum}', flush=True)
    return destination


def verify(destination):
    with zipfile.ZipFile(destination) as archive:
        prefix = 'traffic-distillation/'
        manifest = json.loads(archive.read(prefix + MANIFEST))
        expected = {prefix + name for name in manifest['files']} | {prefix + MANIFEST}
        names = archive.namelist()
        if len(set(names)) != len(names) or set(names) != expected:
            raise ValueError('Archive file list differs from manifest')
        for name, metadata in manifest['files'].items():
            digest, size = hashlib.sha256(), 0
            with archive.open(prefix + name) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
                    size += len(chunk)
            if size != metadata['bytes'] or digest.hexdigest() != metadata['sha256']:
                raise ValueError(f'Checksum mismatch: {name}')
    print(f'Archive verification OK: {len(manifest["files"])} files', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=REPOSITORY_ROOT.parent / 'traffic-distillation-submission.zip')
    parser.add_argument('--verify', type=Path, help='Verify every file in an existing archive')
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        verify(package(REPOSITORY_ROOT, args.output))
