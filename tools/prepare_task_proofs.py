"""Before starting monitoring, evaluate the two exact UI instructions on an EA6530."""
import argparse
import json
from pathlib import Path
import platform
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from language_backend import LanguageBackend, TASK_SYSTEM, TASK_TOOLS
from language_runtime.stage_models import MANIFEST, validate
from language_runtime.task_proof import EXAMPLES, file_stats, fingerprint, prompt_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "language_runtime/task_proofs.json")
    args = parser.parse_args()
    if platform.machine() != "riscv64":
        parser.error("请在 EA6530 开发板上运行")
    backend = LanguageBackend("board")
    folder = backend._source().parent
    manifest = MANIFEST["qwen"]
    validate(folder, manifest)
    identity = file_stats(folder, manifest)
    results = {}
    for text in EXAMPLES:
        result = backend.task_intent(text)
        if not result.get("executed") or result.get("outputs") != ["1"]:
            raise RuntimeError(f"Qwen 未批准示例指令 {text!r}: {result}")
        results[text] = result
    if file_stats(folder, manifest) != identity:
        raise RuntimeError("验证期间模型已更改")
    proof = dict(model_sha256=fingerprint(manifest), verified_file_stats=identity,
                 prompt_sha256=prompt_identity(ROOT / "language_runtime", TASK_SYSTEM, TASK_TOOLS),
                 results=results)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent,
                                     delete=False) as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
        f.write("\n")
    Path(f.name).chmod(0o644)
    Path(f.name).replace(args.output)
    print(json.dumps({k:v["total_ms"] for k,v in results.items()},ensure_ascii=False))


if __name__ == "__main__":
    main()
