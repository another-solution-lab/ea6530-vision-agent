"""Identify compatible pairs by their complete released NB and tokenizer signatures."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path


@dataclass(frozen=True)
class ClipProfile:
    model_id: str
    image_name: str
    text_name: str
    image_sha256: str
    text_sha256: str
    image_scale: float = 0.0

    @property
    def hashes(self):
        return {self.image_name: self.image_sha256, self.text_name: self.text_sha256,
                "vocab.txt": "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"}

    @property
    def is_a16w8(self):
        return bool(self.image_scale)

    def assets_dir(self, model_dir):
        return Path(model_dir) / "assets" if self.image_scale else Path(__file__).resolve().parent


FP16 = ClipProfile("cnclip-round3-s11-2", "cnclip_image_float16.nb", "cnclip_text_float16.nb",
                   "e769deb49c20bdbe549fb8f227bf2bb152d7df19b032e51fe1d877d7ccc9f2f6",
                   "e89aa326ef41c701bf84286cc0807548c87af5e6edd80be09aba4d4dbaf3faa5")
A16W8 = ClipProfile("cnclip-s11-2-a16w8", "clip_s11_2_image_Ai16Wpcqi8.nb",
                    "clip_s11_2_text_Ai16Wpcqi8.nb",
                    "c33c4b6d30c1acb93820324d8a6a07075d05c444dafd9d2c5ad641e137402ee6",
                    "24410a20301306c4af813be0e208a605a81a249fa94983368a05f8a5ff63aeda",
                    6.548957753693685e-05)
D_EXTEND_A16W8 = ClipProfile("cnclip-d-extend-a16w8", "clip_d_extend_image_Ai16Wpcqi8.nb",
                             "clip_d_extend_text_Ai16Wpcqi8.nb",
                             "6ec0fb1f78e8381a7e60dfa2deaff4d45901f978138300cc23278fd4751f28cd",
                             "6dd2c81e00988cdb47f26a4b90d9c5cfe1e1cdac8f58fb0f4da6c568d4cf63d5",
                             6.548957753693685e-05)
PROFILES = (FP16, A16W8, D_EXTEND_A16W8)
A16W8_MODEL_IDS = frozenset(p.model_id for p in PROFILES if p.is_a16w8)


def profile_by_id(model_id):
    return next((p for p in PROFILES if p.model_id == model_id), None)


@lru_cache(maxsize=12)
def _digest(path, inode, size, modified, changed):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identify(directory, verify_files=True):
    directory = Path(directory)
    manifest = {}
    for line in (directory / "CNCLIP.sha256").read_text().splitlines():
        if not line.strip():
            continue
        digest, filename = line.split(maxsplit=1)
        name = filename.lstrip("*")
        if name in manifest:
            raise ValueError("CN-CLIP 清单包含重复文件")
        manifest[name] = digest
    profile = next((p for p in PROFILES if manifest == p.hashes), None)
    if profile is None:
        raise ValueError("CN-CLIP 图、文与词表签名组合未知")
    if verify_files:
        for name, expected in manifest.items():
            path = directory / name
            stat = path.stat()
            if _digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != expected:
                raise ValueError(f"CN-CLIP 文件校验失败：{name}")
    return profile
