"""Verify an EA6530 InternVL board bundle and atomically select it for the next service start."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_runtime.contract import TOKENIZER_SHA, check_profile
from vlm_runtime.stage_models import FILES, WEIGHTS


def digest(file):
    result = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify(folder, expected_variant=None):
    variant, slots = check_profile(folder)
    if expected_variant is not None and variant != expected_variant:
        raise ValueError(f"模型变体不符：期望 {expected_variant}，实际 {variant}")
    for name in FILES:
        if not (folder / name).is_file():
            raise ValueError(f"缺少模型文件 {name}")
    for name, expected in (("internvl_chat_strip.alm", WEIGHTS[variant]),
                           ("tokenizer.json", TOKENIZER_SHA)):
        if digest(folder / name) != expected:
            raise ValueError(f"模型文件校验失败 {name}")
    return variant, slots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("directory", type=Path, nargs="?")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--check-directory", type=Path, metavar="PATH",
                      help="仅核验实际使用的模型目录，不切换 current")
    parser.add_argument("--expect", choices=sorted(WEIGHTS),
                        help="指定部署需要的模型变体，校验成功后才允许切换")
    args = parser.parse_args()
    location = ROOT / "models" / "internvl35"
    current = location / "current"
    chosen = (current if args.check else args.check_directory or args.directory).resolve(strict=True)
    if args.check_directory is None and chosen.parent != location.resolve():
        parser.error("请先把选中的整套引擎安装到 models/internvl35 下的独立目录")
    variant, slots = verify(chosen, args.expect)
    if args.directory is not None:
        with tempfile.TemporaryDirectory(dir=location) as temp:
            link = Path(temp) / "current"
            link.symlink_to(chosen.name)
            os.replace(link, current)
    print(f"InternVL3.5-1B/{variant} · {slots} visual tokens · SHA-256 OK")
