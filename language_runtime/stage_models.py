"""Stage the hash-verified Qwen3-0.6B Acuity bundle from an existing directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
if __package__:
    from .task_proof import STAMP_FILE, file_stats, fingerprint
else:
    from task_proof import STAMP_FILE, file_stats, fingerprint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = json.loads((HERE / 'board_sha256.json').read_text())
PACKAGES = {
    'qwen': ('qwen3-0.6b-ea6530-20261124', 'qwen3_0_6b_20261124', 'fp16_ctx128_cache512'),
}


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            sha.update(block)
    return sha.hexdigest()


def validate(src, files):
    for name, expected in files.items():
        if digest(src / name) != expected:
            raise ValueError(f'{src / name} 与已验证的部署包 SHA256 不符')
    engine = json.loads((src/'engine.json').read_text())
    for key, item in engine.items():
        if key.endswith('_file') and isinstance(item, str) and item not in files:
            raise ValueError(f'engine.json 的 {key} 引用了清单外的文件 {item}')


def stage(kind, explicit, dest):
    files = MANIFEST[kind]
    target = dest / kind
    bench, project, variant = PACKAGES[kind]
    board = Path('/root/workspace/ea6530-llm') / project / 'deployment' / variant
    # Also recognize a valid installed bundle when this script is re-run on the board.
    options = ([Path(explicit).expanduser().resolve()] if explicit else []) + [
        target, ROOT.parent / 'benchmarks' / bench / 'deployment' / variant, board,
        Path('/home/admin/workspace/ea6530-llm') / project / 'deployment' / variant]
    src = next((p for p in options if all((p/n).is_file() for n in files)), None)
    if not src:
        return {'status': 'missing', 'files_expected': len(files), 'known_board_path': str(board)}
    validate(src, files)
    if src != target:
        if target.exists():
            validate(target, files)
        else:
            dest.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.' + kind + '-', dir=str(dest)) as work:
                folder = Path(work) / kind
                folder.mkdir()
                for name in files:
                    try:
                        os.link(src/name, folder/name)
                    except OSError:
                        shutil.copy2(src/name, folder/name)
                os.rename(folder, target)
    # Reuse the installation's full SHA checks without reading 3 GiB per live
    # instruction. A replaced or edited model invalidates these file identities.
    stamp = {'model_sha256': fingerprint(files), 'file_stats': file_stats(target, files)}
    with tempfile.NamedTemporaryFile('w', dir=target, delete=False) as temp:
        json.dump(stamp, temp)
    Path(temp.name).chmod(0o644)
    Path(temp.name).replace(target / STAMP_FILE)
    return {'status': 'verified', 'files': len(files),
            'bytes': sum((target/name).stat().st_size for name in files), 'engine': 'models/' + kind + '/engine.json'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--qwen-source', help='directory containing engine.json and qwen3.alm')
    ap.add_argument('--dest', type=Path, default=ROOT/'models')
    ap.add_argument('--require-all', action='store_true', help='exit nonzero if Qwen bundle is missing')
    opts = ap.parse_args()
    summary = {kind: stage(kind, getattr(opts, kind + '_source'), opts.dest.resolve()) for kind in PACKAGES}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if opts.require_all and any(item['status'] != 'verified' for item in summary.values()):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
