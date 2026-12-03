"""Run on the target with python3 -m clip_runtime.smoke; never substitutes a backend."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from clip_backend import ClipBackend, ROOT


from clip_runtime.profiles import identify


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1048576), b""):
            sha.update(piece)
    return sha.hexdigest()


def timed(call, count):
    call()
    timings = []
    for _ in range(count):
        start = time.perf_counter()
        feature = call()
        timings.append((time.perf_counter() - start) * 1000)
    if feature.shape != (512,) or abs(np.linalg.norm(feature) - 1) > 1e-5:
        raise RuntimeError("invalid feature")
    return feature, dict(p50=round(float(np.percentile(timings, 50)), 2),
                         p95=round(float(np.percentile(timings, 95)), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["ea6530-npu", "onnx-cpu"], required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--image", type=Path, default=ROOT / "samples" / "query-person.jpg")
    parser.add_argument("--text", default="画面中有一个站着的人")
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    hashes = identify(args.model_dir).hashes
    clip = ClipBackend(args.backend, args.model_dir)
    try:
        image, image_ms = timed(lambda: clip.image(args.image), args.repeat)
        text, text_ms = timed(lambda: clip.text(args.text), args.repeat)
        print(json.dumps({
            "backend": clip.backend, "machine": platform.machine(), "platform": platform.system(),
            "model_id": clip.model_id, "model_files_sha256": hashes,
            "embedding_shape": list(image.shape), "repeat_per_input": args.repeat,
            "query": args.text, "image": args.image.name, "image_sha256": digest(args.image),
            "image_text_cosine": float(image @ text),
            "image_encode_ms": image_ms, "text_encode_ms": text_ms,
            "scope": "One warmup per input, measured calls include decode/tokenization, model and L2 normalization.",
        }, ensure_ascii=False, indent=2))
    finally:
        clip.close()


if __name__ == "__main__":
    main()
