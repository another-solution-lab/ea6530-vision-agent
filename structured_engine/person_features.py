"""Per-person crop feature extraction, spatial ownership graph, interior HSV/Lab color
analysis, per-person CLIP contrastive attribute probes, and VLM neutral evidence parser.

Every attribute and carried item is strictly bound to a single `person_id` to prevent
cross-person attribute misbinding (HN1) and background/bottom color leakage (HN2).
"""
import colorsys
import io
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .query_parser import COLOR_SYNONYMS, COLOR_TOKEN_TO_CANON

# ------------------------------------------------------------------------------
# 1. Geometry & Spatial Person-Object Ownership Graph
# ------------------------------------------------------------------------------

def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_inter(a, b):
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def box_iou(a, b):
    inter = box_inter(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def filter_person_boxes(dets, width, height, min_conf=0.32, min_rel_area=0.008, max_persons=6):
    """Deduplicate noisy/nested person boxes (e.g., faces printed on shopping bags or tiny crowd specks)."""
    persons = [
        d for d in dets
        if d["label"] == "person" and d["score"] >= min_conf and d["rel_area"] >= min_rel_area
    ]
    # Also collect handbag/backpack boxes to suppress printed faces inside bags
    bags = [d for d in dets if d["label"] in ("handbag", "backpack", "suitcase") and d["score"] >= 0.25]
    # Sort largest/most confident first
    persons.sort(key=lambda d: (d["score"] * math.sqrt(max(d["rel_area"], 1e-5))), reverse=True)

    kept = []
    for p in persons:
        pb = p["bbox"]
        pa = box_area(pb)
        if pa <= 1.0:
            continue
        # Suppress if >75% inside a bag (printed portrait on shopping bag!)
        if any(box_inter(pb, b["bbox"]) / pa >= 0.72 and box_area(b["bbox"]) < pa * 3.0 for b in bags):
            continue
        # Suppress duplicate or heavily nested tiny ghost person inside an already-kept much larger person
        skip = False
        for k in kept:
            kb = k["bbox"]
            if box_iou(pb, kb) >= 0.65:
                skip = True
                break
            # Small box almost completely enclosed inside a larger person (>85% containment and <22% area)
            if box_inter(pb, kb) / pa >= 0.85 and pa < 0.22 * box_area(kb):
                skip = True
                break
        if not skip:
            kept.append(p)
        if len(kept) >= max_persons:
            break
    # Stable left-to-right ordering for deterministic person_id assignment
    kept.sort(key=lambda d: d["bbox"][0])
    return kept


def bind_items_to_persons(dets, persons, frame_width=None):
    """Bind detected commercial items (backpack/handbag/umbrella/cell phone/laptop) to individual persons.

    Returns:
      per_person_items: list[dict[item_type -> {"score": float, "relation": "strong"|"borderline", "box": list}]]
      unowned_items: list[dict] (items present in scene without a clear carrying person -> HN3 protected!)
    """
    ITEM_MAP = {
        "backpack": "backpack",
        "handbag": "handbag",
        "umbrella": "umbrella",
        "cell phone": "phone",
        "laptop": "laptop",
    }
    MIN_CONF = {
        "backpack": 0.22,
        "handbag": 0.22,
        "umbrella": 0.24,
        "cell phone": 0.20,
        "laptop": 0.24,
    }

    per_person = [{} for _ in persons]
    unowned = []

    for d in dets:
        lbl = d["label"]
        if lbl not in ITEM_MAP or d["score"] < MIN_CONF[lbl]:
            continue
        item_type = ITEM_MAP[lbl]
        ob = d["bbox"]
        oa = max(1.0, box_area(ob))
        ocx, ocy = 0.5 * (ob[0] + ob[2]), 0.5 * (ob[1] + ob[3])
        ow, oh = ob[2] - ob[0], ob[3] - ob[1]

        best_pidx = None
        best_rel_score = 0.0
        best_tier = None

        for pidx, p in enumerate(persons):
            pb = p["bbox"]
            pw, ph = max(1.0, pb[2] - pb[0]), max(1.0, pb[3] - pb[1])
            contain = box_inter(ob, pb) / oa
            iou = box_iou(ob, pb)
            # Normalized vertical position of item center inside person box (0=head top, 1=feet)
            rel_y = (ocy - pb[1]) / ph
            # Normalized horizontal gap from person box
            h_gap = max(0.0, max(pb[0] - ob[2], ob[0] - pb[2])) / pw
            v_gap = max(0.0, max(pb[1] - ob[3], ob[1] - pb[3])) / ph

            rel_score = 0.0
            tier = None

            if item_type == "backpack":
                # Worn backpack must be on torso/upper-back (NOT sitting on ground near feet!)
                if contain >= 0.45 and 0.12 <= rel_y <= 0.72:
                    rel_score = 0.90 * d["score"] + 0.10 * contain
                    tier = "strong"
                elif contain >= 0.22 and 0.10 <= rel_y <= 0.76 and h_gap <= 0.08:
                    rel_score = 0.65 * d["score"]
                    tier = "borderline"
            elif item_type == "handbag":
                # Carried handbag/shoulder bag overlaps body/side above feet
                if contain >= 0.35 and 0.20 <= rel_y <= 0.85:
                    rel_score = 0.85 * d["score"] + 0.15 * contain
                    tier = "strong"
                elif (contain >= 0.12 or (h_gap <= 0.12 and v_gap == 0.0)) and 0.20 <= rel_y <= 0.88:
                    rel_score = 0.60 * d["score"]
                    tier = "borderline"
            elif item_type == "umbrella":
                # Held umbrella is held above/around person's upper half; watch out for huge fixed patio umbrellas!
                horiz_overlap = max(0.0, min(ob[2], pb[2]) - max(ob[0], pb[0])) / max(1.0, min(ow, pw))
                # Patio/beach umbrellas are far wider than the person (>2.4x width) OR span >52% of entire frame width with low containment
                giant_canopy = (
                    ((ow > 2.4 * pw) and (ob[3] < pb[1] + 0.15 * ph))
                    or (frame_width is not None and ow > 0.52 * frame_width and contain < 0.45)
                )
                if not giant_canopy and horiz_overlap >= 0.35 and (contain >= 0.10 or (v_gap <= 0.18 and ob[3] >= pb[1] - 0.18 * ph)):
                    if rel_y <= 0.65 and ow <= 2.2 * pw:
                        rel_score = 0.88 * d["score"] + 0.12 * horiz_overlap
                        tier = "strong"
                    else:
                        rel_score = 0.58 * d["score"]
                        tier = "borderline"
                elif horiz_overlap >= 0.20 and v_gap <= 0.25 and rel_y <= 0.55:
                    rel_score = 0.50 * d["score"]
                    tier = "borderline"
            elif item_type == "phone":
                # Held phone must overlap person above knees (not on pillow/desk far away)
                if contain >= 0.55 and 0.08 <= rel_y <= 0.80:
                    rel_score = 0.92 * d["score"]
                    tier = "strong"
                elif (contain >= 0.20 or (h_gap <= 0.10 and v_gap <= 0.08)) and 0.05 <= rel_y <= 0.82:
                    rel_score = 0.62 * d["score"]
                    tier = "borderline"
            elif item_type == "laptop":
                # Used/carried laptop overlaps lap/hands or sits immediately in front of person's upper-mid body
                if contain >= 0.35 and 0.25 <= rel_y <= 1.05:
                    rel_score = 0.88 * d["score"] + 0.12 * contain
                    tier = "strong"
                elif (contain >= 0.08 or (h_gap <= 0.28 and v_gap <= 0.12)) and 0.25 <= rel_y <= 1.15:
                    rel_score = 0.65 * d["score"]
                    tier = "borderline"

            if rel_score > best_rel_score:
                best_rel_score = rel_score
                best_pidx = pidx
                best_tier = tier

        if best_pidx is not None:
            prev = per_person[best_pidx].get(item_type)
            if prev is None or best_rel_score > prev["score"]:
                per_person[best_pidx][item_type] = {
                    "score": round(float(best_rel_score), 4),
                    "det_score": round(float(d["score"]), 4),
                    "relation": best_tier,
                    "box": ob,
                }
        else:
            unowned.append({"item": item_type, "score": round(float(d["score"]), 4), "box": ob})

    return per_person, unowned


# ------------------------------------------------------------------------------
# 2. Interior Garment HSV/RGB Color Analyzer (immune to background walls HN2!)
# ------------------------------------------------------------------------------

def _classify_pixel_color(r, g, b):
    """Map RGB (0..255) to canonical clothing color bucket."""
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    h_deg = h * 360.0
    if v < 0.26:
        return "black"
    if s < 0.16:
        if v >= 0.72:
            return "white"
        if v <= 0.34:
            return "black"
        return "gray"
    if s < 0.24 and v >= 0.78:
        return "white"
    if h_deg < 14 or h_deg >= 342:
        if v < 0.40:
            return "brown" if h_deg >= 5 else "red"
        return "pink" if (s < 0.48 and v > 0.72) else "red"
    if 14 <= h_deg < 36:
        return "brown" if v < 0.52 else "orange"
    if 36 <= h_deg < 66:
        return "brown" if v < 0.45 else "yellow"
    if 66 <= h_deg < 165:
        return "green"
    if 165 <= h_deg < 258:
        return "blue"
    if 258 <= h_deg < 312:
        return "purple"
    return "pink" if v > 0.60 else "red"


def analyze_garment_colors(rgb_img: Image.Image, bbox):
    """Extract upper-torso and lower-leg interior color distributions (zero wall leakage!)."""
    W, H = rgb_img.size
    x0, y0, x1, y1 = bbox
    bw, bh = max(4.0, x1 - x0), max(4.0, y1 - y0)

    def region_dist(fx0, fy0, fx1, fy1):
        rx0 = max(0, min(W - 2, int(x0 + fx0 * bw)))
        ry0 = max(0, min(H - 2, int(y0 + fy0 * bh)))
        rx1 = max(rx0 + 2, min(W, int(x0 + fx1 * bw)))
        ry1 = max(ry0 + 2, min(H, int(y0 + fy1 * bh)))
        patch = rgb_img.crop((rx0, ry0, rx1, ry1)).resize((20, 20), Image.Resampling.BILINEAR)
        arr = np.asarray(patch, dtype=np.uint8).reshape(-1, 3)
        counts = {}
        # Subsample every pixel of 20x20=400 pixels
        for r, g, b in arr:
            c = _classify_pixel_color(int(r), int(g), int(b))
            counts[c] = counts.get(c, 0) + 1
        total = float(len(arr))
        return {k: round(v / total, 4) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}

    # Upper torso interior (excludes head top 18%, arms outer 26%, and pants bottom 50%)
    upper_dist = region_dist(0.28, 0.20, 0.72, 0.48)
    # Lower clothing interior (only meaningful if person box is tall enough to show legs)
    aspect = bh / max(1.0, bw)
    lower_dist = region_dist(0.28, 0.56, 0.72, 0.86) if aspect >= 1.25 else {}
    return upper_dist, lower_dist


# ------------------------------------------------------------------------------
# 3. Per-Person Crop & Head Crop CLIP Contrastive Attribute Bank (CLIP-d-extend)
# ------------------------------------------------------------------------------

# Aligned with CLIP-d-extend's actual fine-tuning Chinese prompts!
PERSON_CLIP_PROMPTS = {
    "upper": {
        "black": ["穿黑色上衣的人", "上身穿着黑色外套或T恤的人"],
        "white": ["穿白色上衣的人", "上身穿着白色衬衫或T恤的人"],
        "gray": ["穿灰色上衣的人", "上身穿着灰色衣服的人"],
        "red": ["穿红色上衣的人", "上身穿着红色外套或T恤的人"],
        "blue": ["穿蓝色上衣的人", "上身穿着蓝色衣服的人"],
        "green": ["穿绿色上衣的人", "上身穿着绿色衣服的人"],
        "yellow": ["穿黄色上衣的人", "上身穿着黄色卫衣或T恤的人"],
        "orange": ["穿橙色上衣的人", "上身穿着橘色衣服的人"],
        "brown": ["穿棕色上衣的人", "上身穿着褐色或卡其色衣服的人"],
        "pink": ["穿粉色上衣的人"],
        "purple": ["穿紫色上衣的人"],
    },
    "lower": {
        "black": ["下身穿着黑色衣物的人", "穿黑色长裤或短裤的人"],
        "white": ["下身穿着白色衣物的人", "穿白色裤子或短裤的人"],
        "gray": ["下身穿着灰色衣物的人", "穿灰色长裤的人"],
        "blue": ["下身穿着蓝色衣物的人", "穿蓝色牛仔裤的人"],
        "brown": ["下身穿着棕色或卡其色裤子的人"],
        "red": ["下身穿着红色裤子或裙子的人"],
        "green": ["下身穿着绿色裤子的人"],
        "yellow": ["下身穿着黄色裤子或裙子的人"],
    },
    "hat_pos": ["戴帽子的人", "头上戴着帽子或头盔的人"],
    "hat_neg": ["没戴帽子的人", "露着头发没戴帽子的人"],
    "glasses_pos": ["戴眼镜的人", "脸上戴着眼镜或墨镜的人"],
    "glasses_neg": ["没戴眼镜的人", "脸上没有戴眼镜的人"],
    "gender_male": ["一位男性", "男人或男孩"],
    "gender_female": ["一位女性", "女人或女孩"],
    "age": {
        "child": ["儿童或小孩", "年幼的小朋友"],
        "young": ["年轻人或青年人", "二十多岁的青年"],
        "middle": ["中年人", "四十多岁的中年男女"],
        "elderly": ["老年人或老人", "白发苍苍的老人"],
    },
    "carry": {
        "backpack": ["背双肩包的人", "背上有双肩背包的行人"],
        "handbag": ["背着肩背包的人", "手里提着包或挎包的人"],
        "umbrella": ["手里拿着雨伞或打伞的人", "撑着伞的行人"],
        "phone": ["手里拿着手机看手机或打电话的人", "低头看手机的人"],
        "laptop": ["拿着或正在使用笔记本电脑的人", "面前放着笔记本电脑办公的人"],
        "empty": ["空手走路什么也没拿的人", "身上没背包手里没拿东西的人"],
    },
}


class PersonClipProber:
    """Pre-encodes the Chinese attribute prompt bank once (~0.7s) and scores any person/head
    512D embedding in <0.2ms on CPU!
    """

    def __init__(self, clip_backend):
        self.clip = clip_backend
        self.bank = {}

        def avg_vec(prompts):
            vecs = [np.asarray(clip_backend.text(p), dtype=np.float32) for p in prompts]
            mean = np.mean(vecs, axis=0)
            n = float(np.linalg.norm(mean))
            return (mean / max(n, 1e-12)).astype(np.float32)

        self.upper_keys = list(PERSON_CLIP_PROMPTS["upper"].keys())
        self.upper_mat = np.stack([avg_vec(PERSON_CLIP_PROMPTS["upper"][k]) for k in self.upper_keys])

        self.lower_keys = list(PERSON_CLIP_PROMPTS["lower"].keys())
        self.lower_mat = np.stack([avg_vec(PERSON_CLIP_PROMPTS["lower"][k]) for k in self.lower_keys])

        self.hat_pos = avg_vec(PERSON_CLIP_PROMPTS["hat_pos"])
        self.hat_neg = avg_vec(PERSON_CLIP_PROMPTS["hat_neg"])

        self.glasses_pos = avg_vec(PERSON_CLIP_PROMPTS["glasses_pos"])
        self.glasses_neg = avg_vec(PERSON_CLIP_PROMPTS["glasses_neg"])

        self.male_vec = avg_vec(PERSON_CLIP_PROMPTS["gender_male"])
        self.female_vec = avg_vec(PERSON_CLIP_PROMPTS["gender_female"])

        self.age_keys = list(PERSON_CLIP_PROMPTS["age"].keys())
        self.age_mat = np.stack([avg_vec(PERSON_CLIP_PROMPTS["age"][k]) for k in self.age_keys])

        self.carry_keys = [k for k in PERSON_CLIP_PROMPTS["carry"] if k != "empty"]
        self.carry_mat = np.stack([avg_vec(PERSON_CLIP_PROMPTS["carry"][k]) for k in self.carry_keys])
        self.carry_empty = avg_vec(PERSON_CLIP_PROMPTS["carry"]["empty"])

    @staticmethod
    def _softmax(scores, temp=18.0):
        x = (scores - np.max(scores)) * temp
        e = np.exp(x)
        return e / np.sum(e)

    def score_person(self, body_vec: np.ndarray, head_vec: np.ndarray, upper_hsv: dict, lower_hsv: dict):
        """Return calibrated attribute probabilities/margins for ONE person."""
        # Upper color: fuse CLIP body_vec (70%) + interior torso HSV color prior (30%)
        u_raw = self.upper_mat @ body_vec
        u_clip_prob = self._softmax(u_raw, temp=22.0)
        u_scores = {}
        for i, k in enumerate(self.upper_keys):
            hsv_p = float(upper_hsv.get(k, 0.0))
            u_scores[k] = round(float(0.68 * u_clip_prob[i] + 0.32 * hsv_p), 4)

        # Lower color: fuse CLIP body_vec (65%) + interior legs HSV color prior (35%)
        l_raw = self.lower_mat @ body_vec
        l_clip_prob = self._softmax(l_raw, temp=22.0)
        l_scores = {}
        for i, k in enumerate(self.lower_keys):
            hsv_p = float(lower_hsv.get(k, 0.0))
            l_scores[k] = round(float(0.65 * l_clip_prob[i] + 0.35 * hsv_p) if lower_hsv else float(l_clip_prob[i]), 4)

        # Hat: combine head_vec (65%) + body_vec (35%) contrastive margin
        hat_pos_s = 0.65 * float(head_vec @ self.hat_pos) + 0.35 * float(body_vec @ self.hat_pos)
        hat_neg_s = 0.65 * float(head_vec @ self.hat_neg) + 0.35 * float(body_vec @ self.hat_neg)
        hat_margin = round(hat_pos_s - hat_neg_s, 4)

        # Glasses: head_vec strongly preferred (80% head + 20% body)
        gl_pos_s = 0.80 * float(head_vec @ self.glasses_pos) + 0.20 * float(body_vec @ self.glasses_pos)
        gl_neg_s = 0.80 * float(head_vec @ self.glasses_neg) + 0.20 * float(body_vec @ self.glasses_neg)
        glasses_margin = round(gl_pos_s - gl_neg_s, 4)

        # Gender: head + body balanced
        m_s = 0.55 * float(head_vec @ self.male_vec) + 0.45 * float(body_vec @ self.male_vec)
        f_s = 0.55 * float(head_vec @ self.female_vec) + 0.45 * float(body_vec @ self.female_vec)
        gender_margin = round(m_s - f_s, 4)  # >0 male, <0 female

        # Age: head_vec (70%) + body_vec (30%)
        age_raw = 0.70 * (self.age_mat @ head_vec) + 0.30 * (self.age_mat @ body_vec)
        age_prob = self._softmax(age_raw, temp=20.0)
        age_scores = {k: round(float(age_prob[i]), 4) for i, k in enumerate(self.age_keys)}

        # Carrying: body_vec vs empty-handed baseline
        c_raw = self.carry_mat @ body_vec
        c_emp = float(body_vec @ self.carry_empty)
        carry_margins = {k: round(float(c_raw[i] - c_emp), 4) for i, k in enumerate(self.carry_keys)}

        return {
            "upper_scores": u_scores,
            "lower_scores": l_scores,
            "hat_margin": hat_margin,
            "hat_pos": round(hat_pos_s, 4),
            "glasses_margin": glasses_margin,
            "glasses_pos": round(gl_pos_s, 4),
            "gender_margin": gender_margin,
            "age_scores": age_scores,
            "carry_margins": carry_margins,
        }


class PersonAttrLinearProbe:
    """Pure-NumPy 15.7 KiB Linear Probe trained on 968 strictly disjoint PA-100K pedestrians.

    Runs in ~0.05 ms on RISC-V CPU (0 MiB NPU) on `[body_vec, head_vec]` to dramatically improve
    small-face glasses and surveillance hat recall without sacrificing precision.
    """

    def __init__(self, weights_path=None):
        p = Path(weights_path) if weights_path else (Path(__file__).resolve().parent / "person_attr_probe.npz")
        self.weights = {}
        self.enabled = False
        if p.is_file():
            with np.load(p, allow_pickle=False) as z:
                for name in ("hat", "glasses", "backpack", "handbag", "any_bag"):
                    if f"{name}_w" in z and f"{name}_b" in z:
                        self.weights[name] = (
                            np.asarray(z[f"{name}_w"], dtype=np.float32),
                            float(z[f"{name}_b"][0]),
                        )
            self.enabled = bool(self.weights)

    def score(self, body_vec: np.ndarray, head_vec: np.ndarray) -> dict:
        if not self.enabled:
            return {}
        bh = np.concatenate([body_vec, head_vec], axis=0).astype(np.float32, copy=False)
        out = {}
        for name, (w, b) in self.weights.items():
            x = bh if len(w) == len(bh) else body_vec
            z = float(w @ x + b)
            z = max(-20.0, min(20.0, z))
            out[name] = round(1.0 / (1.0 + math.exp(-z)), 4)
        return out


# ------------------------------------------------------------------------------
# 4. Single-Person Crop VLM Structured Attribute Extractor & Parser
# ------------------------------------------------------------------------------

# Terse, zero-echo single-person prompts (benchmarked on EM20-DK InternVL3.5-1B flash64!)
VLM_PERSON_BODY_PROMPT = (
    "看图中这一个人，按顺序用分号写7项结果："
    "上衣颜色；下装颜色；戴帽或无帽；戴眼镜或无眼镜；男或女；儿童或青年或中年或老人；手持或背着的包伞手机电脑(没有写无)。只写结果不解释。"
)
VLM_HEAD_DETAIL_PROMPT = (
    "只看此人头部和脸部，直接用分号写4项："
    "戴帽或无帽；戴眼镜或无眼镜；男或女；儿童或青年或中年或老人。只写结果不解释。"
)
VLM_PET_VERIFY_PROMPT = (
    "图中主体是真实活猫、真实活狗，还是墙上涂鸦、图画海报、雕像玩偶或其他物体？只回答：活猫、活狗、或非宠物。"
)
VLM_TWOWHEEL_PROMPT = (
    "图中这辆两轮车是重型/燃油摩托车，还是轻便电动自行车/脚踏自行车？若是燃油摩托车答：燃油摩托车；若是轻便电动自行车或自行车答：电动自行车。只答一个词。"
)
VLM_CARRY_VERIFY_PROMPT = (
    "看图中人物与{item_cn}的位置，只选最符合的一项："
    "A.人正亲手拿着、背在肩上或撑着；"
    "B.放在地上、桌上、椅子旁、靠在背后或固定立在旁边；"
    "C.图中没有此物。只答字母A、B或C。"
)
VLM_LAPTOP_VERIFY_PROMPT = (
    "看图中人物与笔记本电脑的关系，只选最符合的一项："
    "A.人正抱着、拿着或双手正操作使用笔记本电脑；"
    "B.电脑只是闲置在旁边桌上，人并未操作或携带；"
    "C.图中没有电脑。只答字母A、B或C。"
)

_VLM_COLOR_RE = re.compile(
    "|".join(re.escape(t) for t in sorted(COLOR_TOKEN_TO_CANON, key=len, reverse=True))
)
_VLM_NEG = re.compile(r"没有|未见|未戴|不戴|不穿|无|空手|并非|不是|看不到|看不清|不清|未知|无法")
_FIELD_SPLIT_RE = re.compile(
    r"(?<!^)(?=(?:\d+[\.、]\s*)?(?:上衣颜色|下装颜色|下装色彩|裤子或裙子颜色|戴帽或无帽|戴帽/无帽|是否戴帽|头上有无帽子|帽子或无帽|"
    r"戴眼镜或无眼镜|戴眼镜/无眼镜|戴眼镜或无镜眼|饮眼或无眼镜|是否有眼镜|脸上有无眼镜|头部特征或无|"
    r"性别|男或女|女或女|年龄段|年龄范围|年龄或|人物年龄|儿童或青年|手持或背着|持有或背着|持手或背着|存在手或背|手持/背着|持有物品|手中物品|手中或背着|其他物品|其他信息|手机电脑|电子设备|是否持有)[（(]?[^：:]{0,12}[)）]?[：:])"
)


def _strip_key_prefix(seg: str) -> str:
    """Strip list bullets/numbers and echoed field keys like '1. 头上有无帽子：有'."""
    if not seg:
        return ""
    s = re.sub(r"^\s*(?:[-*•]\s*)?(?:\*\*)?\s*(?:\d+[\.、\)）]\s*)?", "", seg).strip()
    s = s.replace("**", "").strip()
    for sep in ("：", ":"):
        if sep in s:
            left, right = s.split(sep, 1)
            if len(left) <= 28 and right.strip():
                return right.strip()
    return s


def _extract_color_token(segment: str):
    val = _strip_key_prefix(segment)
    if not val:
        return "unknown"
    if re.search(r"看不清|无法|未知|不确定|^无$", val):
        return "unknown"
    if "深色" in val and not _VLM_COLOR_RE.search(val):
        return "black"
    if "浅色" in val and not _VLM_COLOR_RE.search(val):
        return "white"
    m = _VLM_COLOR_RE.search(val)
    return COLOR_TOKEN_TO_CANON[m.group(0)] if m else "unknown"


def _parse_bool_val(seg: str, pos_words: str, reject_words: str = ""):
    val = _strip_key_prefix(seg)
    if not val:
        return None
    if re.search(r"看不清|不清|未知|无法|不确定|未确定|不能准确|可能|似乎|疑似|好像", val):
        return None
    # "无帽子" contains the positive noun "帽子"; it is one negative
    # proposition, not two contradictory answers. Count positive mentions only
    # after removing explicit negated mentions of this attribute.
    noun = r"(?:眼镜|墨镜|太阳镜)" if "眼镜" in pos_words and "帽" not in pos_words else r"(?:帽子?|头盔|头饰|鸭舌帽|棒球帽|渔夫帽|草帽|宽檐帽|针织帽|贝雷帽)"
    negative = re.compile(r"(?:没有|没戴|未戴|不戴|未见|不是|并非|无)(?:戴着?|佩戴)?(?:任何)?" + noun)
    remaining = negative.sub("", val)
    has_neg = remaining != val or bool(re.fullmatch(r"无|否|没有|未戴|不戴|未见", val))
    has_pos = bool(re.search(pos_words, remaining))
    if has_neg and has_pos:
        return None
    if reject_words and re.search(reject_words, val) and not re.search(r"帽子|鸭舌帽|棒球帽|渔夫帽|草帽|针织帽", val):
        return False
    if has_neg:
        return False
    if has_pos:
        return True
    return None


def _parse_gender_val(seg: str):
    val = _strip_key_prefix(seg)
    if not val or re.search(r"未知|无法|不确定|未确定", val):
        return "unknown"
    has_m = bool(re.search(r"男性|男人|男生|男孩|^男$", val))
    has_f = bool(re.search(r"女性|女人|女生|女孩|^女$", val))
    if has_m and not has_f:
        return "male"
    if has_f and not has_m:
        return "female"
    return "unknown"


def _parse_age_val(seg: str):
    val = _strip_key_prefix(seg)
    if not val or re.search(r"未知|无法|不确定|未确定", val):
        return "unknown"
    found = []
    if re.search(r"儿童|小孩|孩子|小朋友", val):
        found.append("child")
    if re.search(r"青年|年轻|青少年", val):
        found.append("young")
    if re.search(r"中年", val):
        found.append("middle")
    if re.search(r"老人|老年|年长|中老年", val):
        found.append("elderly")
    if len(found) == 1:
        return found[0]
    if len(found) == 2:
        pair = tuple(found)
        if pair == ("young", "middle"):
            return "young_middle"
        if pair == ("middle", "elderly"):
            return "middle_elderly"
        if pair == ("child", "young"):
            return "young"
    return "unknown"


def parse_vlm_person_answer(body_ans: str, head_ans: str = "") -> dict:
    """Parse terse/neutral Chinese single-person VLM observations into canonical structured JSON."""
    out = {
        "upper": "unknown",
        "lower": "unknown",
        "hat": None,
        "glasses": None,
        "gender": "unknown",
        "age": "unknown",
        "carrying": [],
    }
    if not body_ans and not head_ans:
        return out
    text = re.split(r"\n\s*(?:结果如下|注意|说明|\*\*注意)", body_ans or "")[0]
    text = text.replace("\n", "；").strip()
    text = _FIELD_SPLIT_RE.sub("；", text)
    parts = [p.strip() for p in re.split(r"[；;。]|,\s*(?=[^,]{1,20}[:：])", text) if p.strip()]

    upper_seg = lower_seg = hat_seg = glasses_seg = gender_seg = age_seg = carry_seg = ""

    # 1. Explicit keyed segments first ("上衣颜色：...", "下装颜色：...", etc.)
    for p in parts:
        p_clean = re.sub(r"^\s*(?:[-*•]\s*)?(?:\*\*)?\s*(?:\d+[\.、\)）]\s*)?", "", p).replace("**", "").strip()
        key = p_clean.split("：", 1)[0].split(":", 1)[0] if ("：" in p_clean or ":" in p_clean) else p_clean
        val = _strip_key_prefix(p_clean)
        if any(k in key for k in ("上衣", "上身")) and not upper_seg:
            upper_seg = p_clean
        elif any(k in key for k in ("下装", "下身", "裤", "裙")) and not lower_seg:
            lower_seg = p_clean
        elif (any(k in key for k in ("帽", "头盔", "头饰")) or ("帽" in val and "眼镜" not in val)) and not hat_seg:
            hat_seg = p_clean
        elif (any(k in key for k in ("眼镜", "墨镜", "镜眼")) or "眼镜" in val or "墨镜" in val or "太阳镜" in val) and not glasses_seg:
            glasses_seg = p_clean
        elif any(k in key for k in ("性别", "男或女", "女或女", "男性", "女性", "男人", "女人", "男生", "女生", "男孩", "女孩")) and not gender_seg:
            if "年龄" not in key:
                gender_seg = p_clean
        elif any(k in key for k in ("年龄", "儿童", "小孩", "青年", "年轻", "青少年", "中年", "老人", "老年")) and not age_seg:
            age_seg = p_clean
        elif any(k in key for k in ("携带", "手持", "持有", "持手", "背着", "背上", "随身", "物品", "空手", "包", "伞", "手机", "电脑", "笔记本", "电子")) and not carry_seg:
            carry_seg = p_clean

    # 2. Positional binding for clean list/semicolon answers ("1. 蓝色；2. 灰色；3. 无；4. 无；5. 男；6. 青年；7. 无")
    cleaned_parts = [re.sub(r"^\s*(?:[-*•]\s*)?(?:\*\*)?\s*(?:\d+[\.、\)）]\s*)?", "", p).replace("**", "").strip() for p in parts]
    if not upper_seg and len(cleaned_parts) >= 1 and not any(k in cleaned_parts[0] for k in ("帽", "眼镜", "性别", "年龄")):
        upper_seg = cleaned_parts[0]
    if not lower_seg and len(cleaned_parts) >= 2 and not any(k in cleaned_parts[1] for k in ("帽", "眼镜", "性别", "年龄")):
        lower_seg = cleaned_parts[1]
    if not hat_seg and len(cleaned_parts) >= 3:
        hat_seg = cleaned_parts[2]
    if not glasses_seg and len(cleaned_parts) >= 4:
        glasses_seg = cleaned_parts[3]
    if not gender_seg and len(cleaned_parts) >= 5:
        gender_seg = cleaned_parts[4]
    if not age_seg and len(cleaned_parts) >= 6:
        age_seg = cleaned_parts[5]
    if not carry_seg and len(cleaned_parts) >= 7:
        carry_seg = "；".join(cleaned_parts[6:])

    out["upper"] = _extract_color_token(upper_seg)
    out["lower"] = _extract_color_token(lower_seg)

    b_hat = _parse_bool_val(hat_seg, r"戴帽|带帽|戴着?|有帽|帽子|头盔|鸭舌帽|棒球帽|渔夫帽|草帽|宽檐帽|针织帽|贝雷帽|^有$", reject_words=r"耳机")
    b_glasses = _parse_bool_val(glasses_seg, r"戴眼镜|戴着?|有眼镜|墨镜|太阳镜|眼镜|^有$")
    b_gender = _parse_gender_val(gender_seg)
    b_age = _parse_age_val(age_seg)

    out["hat"] = b_hat
    out["glasses"] = b_glasses
    out["gender"] = b_gender
    out["age"] = b_age

    # Optional head close-up merge only if explicitly provided
    if head_ans:
        h_text = (head_ans or "").replace("\n", "；").strip()
        h_parts = [p.strip() for p in re.split(r"[；;。，,]", h_text) if p.strip()]
        h_hat = h_glasses = None
        h_gender = h_age = "unknown"
        for p in h_parts:
            if any(k in p for k in ("帽", "头盔", "头饰")) and h_hat is None:
                h_hat = _parse_bool_val(p, r"戴帽|带帽|戴着?|有帽|帽子|头盔|鸭舌帽|棒球帽|渔夫帽|草帽|^有$", reject_words=r"耳机")
            if any(k in p for k in ("眼镜", "墨镜")) and h_glasses is None:
                h_glasses = _parse_bool_val(p, r"戴眼镜|戴着?|有眼镜|墨镜|太阳镜|眼镜|^有$")
            if _parse_gender_val(p) != "unknown" and h_gender == "unknown":
                h_gender = _parse_gender_val(p)
            if _parse_age_val(p) != "unknown" and h_age == "unknown":
                h_age = _parse_age_val(p)
        if b_hat is None and h_hat is not None:
            out["hat"] = h_hat
        if b_glasses is True or h_glasses is True:
            out["glasses"] = True
        elif b_glasses is None and h_glasses is not None:
            out["glasses"] = h_glasses
        if b_gender == "unknown" and h_gender != "unknown":
            out["gender"] = h_gender
        if b_age == "unknown" and h_age != "unknown":
            out["age"] = h_age

    # Carried items from body answer (strictly strip prompt-echo segments and never hallucinate tiny phones!)
    carry_texts = [carry_seg] if carry_seg else []
    for p in cleaned_parts:
        if any(k in p for k in ("包", "伞", "电脑", "笔记本")) and p not in carry_texts:
            if not any(k in p for k in ("上衣", "下装", "帽", "眼镜", "性别", "年龄")):
                carry_texts.append(p)
    c_val = "；".join(_strip_key_prefix(x) for x in carry_texts if x)
    # Remove echoed prompt options like "包伞手机电脑(没有写无)"
    c_val = re.sub(r"[^；;\n]*(?:包伞手机电脑|包包手机电脑|包/手机/电脑|没有写无)[^；;\n]*", "", c_val).strip("；; ")
    if c_val and not re.search(r"没有携带|未携带|空手|没有任何|^无$|^没有$", c_val):
        carrying = []
        if re.search(r"双肩包|书包|背包", c_val) and not re.search(r"(?:没|未|不|无).{0,4}(?:双肩包|书包|背包)", c_val):
            carrying.append("backpack")
        if re.search(r"手提包|手拎包|提包|提袋|手提袋|挎包|单肩包|斜挎包|手包|女包|公文包", c_val) and not re.search(r"(?:没|未|不|无).{0,4}(?:包|袋)", c_val):
            carrying.append("handbag")
        if re.search(r"雨伞|遮阳伞|阳伞|伞", c_val) and not re.search(r"(?:没|未|不|无).{0,4}伞", c_val):
            carrying.append("umbrella")
        if re.search(r"笔记本|电脑", c_val) and not re.search(r"(?:没|未|不|无).{0,4}(?:笔记本|电脑)", c_val):
            carrying.append("laptop")
        out["carrying"] = sorted(set(carrying))

    return out


def make_crop_bytes(img_path_or_pil, bbox, pad_x=0.12, pad_top=0.10, pad_bot=0.06, top_frac=1.0, fmt="JPEG"):
    if isinstance(img_path_or_pil, Image.Image):
        rgb = img_path_or_pil
    else:
        with Image.open(img_path_or_pil) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    W, H = rgb.size
    x0, y0, x1, y1 = bbox
    bw, bh = max(4.0, x1 - x0), max(4.0, y1 - y0)
    cx0 = max(0, int(x0 - pad_x * bw))
    cy0 = max(0, int(y0 - pad_top * bh))
    cx1 = min(W, int(x1 + pad_x * bw))
    cy1 = min(H, int(y0 + top_frac * bh + (pad_bot * bh if top_frac >= 0.99 else 0)))
    crop = rgb.crop((cx0, cy0, max(cx0 + 4, cx1), max(cy0 + 4, cy1)))
    out = io.BytesIO()
    if fmt.upper() == "PNG":
        crop.save(out, format="PNG", compress_level=1)
    else:
        crop.save(out, format="JPEG", quality=92)
    return out.getvalue()
