"""Stage the verified runtime files from one or more supported InternVL3.5 ZIPs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

FILES = (
    "engine_strip.json",
    "internvl_chat_strip.alm",
    "processor_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
    "added_tokens.json",
    "special_tokens_map.json",
)
WEIGHTS = {
    "flash64-a16w8": "82ebe176c9afa6b0d5e2791008675516b2aef5704673a14a86f8216b7815d2d0",
    "flash64": "e42eba075d02b4df92374d359def6123a1bb6c45741222fcae3f7fbaa26da490",
    "flash256": "ff1d785379ab08636cdb7d30eefd67c1a44adcd055ec5a5920684b59f8ff2e8d",
    "standard256": "79976e38540d38b5d327a0f4f4fd381ca0717616898c0fed7b412649f2d415fc",
}


def _extract(archive, directory, known):
    manifests = [n for n in archive.namelist() if n.endswith("/SHA256SUMS") and n.count("/") == 1]
    if len(manifests) != 1:
        raise ValueError("expected one package SHA256SUMS")
    prefix = manifests[0].rsplit("/", 1)[0] + "/"
    sums = {
        n.strip(): h
        for h, n in (line.split(maxsplit=1) for line in
                     archive.read(manifests[0]).decode().splitlines() if line.strip())
    }
    bundle_sha = sums.get("board/internvl_chat_strip.alm")
    tag = next((tag for tag, sha in WEIGHTS.items() if sha == bundle_sha), None)
    if tag is None:
        raise ValueError("unsupported InternVL model weights")
    dest = directory / tag
    dest.mkdir()  # Repeated variants in one request must not share output files.
    assets = []
    for name in FILES:
        relative = "board/" + name
        expected = sums[relative]
        member = archive.getinfo(prefix + relative)
        target = dest / name
        if expected in known:
            os.link(known[expected], target)
        else:
            check = hashlib.sha256()
            with archive.open(member) as src, target.open("xb") as out:
                while chunk := src.read(1024 * 1024):
                    out.write(chunk)
                    check.update(chunk)
            if check.hexdigest() != expected:
                raise ValueError(f"asset verification failed: {name}")
            known[expected] = target
        if target.stat().st_size != member.file_size:
            raise ValueError(f"asset size mismatch: {name}")
        assets.append(dict(filename=name, bytes=member.file_size, sha256=expected))
    return tag, assets


def stage(archives, dest):
    if not archives:
        raise ValueError("expected at least one supported model bundle")
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        staging = Path(tmp)
        known, result = {}, {}
        for path in sorted(archives):
            with zipfile.ZipFile(path) as archive:
                tag, assets = _extract(archive, staging, known)
            result[tag] = assets
        manifest = "manifest.json"
        names = [*result, manifest]
        for name in names:
            if (dest / name).exists():
                raise FileExistsError(dest / name)
        (staging / manifest).write_text(json.dumps(result, indent=2) + "\n")
        for name in names:
            (staging / name).rename(dest / name)
        for tag, assets in result.items():
            print(f'{tag}: {sum(x["bytes"] for x in assets)} bytes', flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("archives", nargs="+", type=Path)
    args = ap.parse_args()
    stage(args.archives, args.directory)
