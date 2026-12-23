"""Fetch verified public artifacts and rebuild the complete course report.

Use Python 3.12 and the two numerical environments described in README.md.
This wrapper uses only the standard library and draws no random numbers.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def relative_path(name):
    path = PurePosixPath(name)
    assert name and not path.is_absolute() and '..' not in path.parts and '\\' not in name
    assert path.parts and all(part not in ('', '.') for part in path.parts)
    return Path(*path.parts)


def fetch(record, directory):
    name = record['name']
    assert relative_path(name).name == name
    target = directory / name
    if target.exists():
        assert target.is_file() and target.stat().st_size == record['bytes']
        assert sha(target) == record['sha256'], ('Existing artifact differs', target)
        print('VERIFIED_EXISTING_ARTIFACT', name, flush=True)
        return target
    url = record['url']
    parsed = urllib.parse.urlparse(url)
    assert parsed.scheme == 'https' and parsed.netloc == 'github.com'
    assert parsed.path.startswith('/Yoyomakka/scientific-computing-project-2026/releases/download/')
    pending = target.with_name(target.name + '.download')
    request = urllib.request.Request(url, headers={'User-Agent': 'Scientific-Computing-Reproduction/2'})
    with urllib.request.urlopen(request, timeout=120) as source, pending.open('wb') as destination:
        shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
    assert pending.stat().st_size == record['bytes'], name
    assert sha(pending) == record['sha256'], name
    pending.replace(target)
    print('DOWNLOADED_AND_VERIFIED', name, record['bytes'], flush=True)
    return target


def verify_source(destination):
    inventory = json.loads((destination / 'SOURCE_MANIFEST.json').read_text())
    for name, record in inventory['files'].items():
        path = destination / relative_path(name)
        assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], name
    return inventory


def extract_source(archive, destination):
    assert not destination.exists(), 'A source workspace is created only at a new path'
    destination.mkdir(parents=True)
    with zipfile.ZipFile(archive) as bundle:
        names = set()
        for item in bundle.infolist():
            relative = relative_path(item.filename)
            assert relative not in names and not stat.S_ISLNK(item.external_attr >> 16)
            assert relative.parts[0] in ('scalar', 'diffusion', 'course', 'SOURCE_MANIFEST.json')
            names.add(relative)
        for item in bundle.infolist():
            if item.is_dir():
                continue
            target = destination / relative_path(item.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(item) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    inventory = verify_source(destination)
    expected = {relative_path(name) for name in inventory['files']}
    actual = {path.relative_to(destination) for path in destination.rglob('*')
              if path.is_file() and not any(part.startswith('._') or part == '.DS_Store'
                                           for part in path.relative_to(destination).parts)}
    assert actual == expected | {Path('SOURCE_MANIFEST.json')}
    print('COMPLETE_SOURCE_CAPSULE_VERIFIED', len(expected), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=HERE / 'downloaded_artifacts')
    parser.add_argument('--workspace', type=Path, default=HERE / 'course_workspace')
    parser.add_argument('--output', type=Path, default=HERE / 'reproduced_course')
    parser.add_argument('--scalar-python', type=Path)
    parser.add_argument('--analysis-python', type=Path)
    parser.add_argument('--tex-engine', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--include-wheels', action='store_true', help='Also fetch exact Linux/CUDA installation wheels')
    args = parser.parse_args()
    if not args.prepare_only:
        assert args.scalar_python and args.analysis_python, 'Supply both numerical environments; see README.md'
        assert not args.output.resolve().exists(), 'Choose a new output directory'
    manifest_path = HERE / 'RELEASE_MANIFEST.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['complete_and_verified'] and manifest['schema_version'] == 1
    assert manifest['wrapper_sha256'] == sha(__file__), 'Entry point differs from the release manifest'
    records = manifest['assets']
    assert len({item['name'] for item in records}) == len(records)
    assert sum(item['role'] == 'source' for item in records) == 1
    assert all(item['role'] in ('source', 'raw', 'wheels') for item in records)
    selected = [item for item in records if item['role'] != 'wheels' or args.include_wheels]
    args.artifacts.mkdir(parents=True, exist_ok=True)
    artifacts = {item['name']: fetch(item, args.artifacts.resolve()) for item in selected}
    workspace = args.workspace.resolve()
    receipt_path = workspace / 'PREPARATION.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        assert receipt['release_manifest_sha256'] == sha(manifest_path), 'Workspace belongs to a different release'
    else:
        source = next(item for item in selected if item['role'] == 'source')
        extract_source(artifacts[source['name']], workspace)
        receipt = dict(release_manifest_sha256=sha(manifest_path), imported_archives=[])
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    verify_source(workspace)
    for item in selected:
        if item['role'] == 'source' or item['name'] in receipt['imported_archives']:
            continue
        subprocess.run([sys.executable, str(workspace / 'course/IMPORT_HPC_ARTIFACTS.py'),
                        '--archive', str(artifacts[item['name']]), '--expected-sha256', item['sha256'],
                        '--destination', str(workspace / 'diffusion')], check=True)
        receipt['imported_archives'].append(item['name'])
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    verify_source(workspace)
    receipt['prepared_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    receipt['wrapper_sha256'] = sha(__file__)
    receipt['artifact_sha256'] = {item['name']: item['sha256'] for item in selected}
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    if args.prepare_only:
        print('COURSE_ARTIFACTS_READY', workspace)
        return
    # Resolving a venv's bin/python symlink bypasses its pyvenv.cfg. Keep the
    # executable path inside the selected environment, including through a
    # directory symlink, while making relative CLI paths absolute.
    command = [str(args.analysis_python.absolute()), str(workspace / 'course/REPRODUCE_COURSE.py'),
               'from-raw', '--scalar-source', str(workspace / 'scalar'),
               '--diffusion-source', str(workspace / 'diffusion'),
               '--scalar-python', str(args.scalar_python.absolute()),
               '--analysis-python', str(args.analysis_python.absolute()),
               '--output', str(args.output.resolve())]
    if args.tex_engine:
        command += ['--tex-engine', str(args.tex_engine.resolve())]
    subprocess.run(command, check=True)
    print('PUBLIC_RELEASE_COMPLETE_COURSE_REPRODUCTION_PASSED', args.output.resolve())


if __name__ == '__main__':
    main()
