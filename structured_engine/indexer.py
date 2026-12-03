"""Structured event indexer combining Best-Shot, YOLO26s-640 FP16, Spatial Ownership Graph,
Per-Person/Head CLIP d-extend A16W8, Interior HSV Color, and Targeted VLM Extraction/Verification.
"""
import io
import math
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .best_shot import select_best_shot
from .person_features import (
    PersonAttrLinearProbe,
    VLM_CARRY_VERIFY_PROMPT,
    VLM_HEAD_DETAIL_PROMPT,
    VLM_LAPTOP_VERIFY_PROMPT,
    VLM_PERSON_BODY_PROMPT,
    VLM_PET_VERIFY_PROMPT,
    VLM_TWOWHEEL_PROMPT,
    analyze_garment_colors,
    bind_items_to_persons,
    box_area,
    filter_person_boxes,
    make_crop_bytes,
    parse_vlm_person_answer,
)

ITEM_CN = {
    "backpack": "双肩包或背包",
    "handbag": "手提包或挎包",
    "umbrella": "雨伞",
    "phone": "手机",
    "laptop": "笔记本电脑",
}


def _unit(v):
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr.astype(np.float64)))
    return (arr / np.float32(n)) if n > 1e-12 else arr


def _encode_bytes_clip(clip_backend, img_bytes):
    """Encode in-memory JPEG/PNG bytes via memfd (zero disk writes on eMMC!)."""
    import os
    fd = os.memfd_create("clip-crop.jpg")
    try:
        with os.fdopen(os.dup(fd), "wb") as fp:
            fp.write(img_bytes)
        return _unit(clip_backend.image(f"/proc/self/fd/{fd}"))
    finally:
        os.close(fd)


def parse_pet_vlm_note(orig_label: str, det_score: float, note: str) -> str:
    """Parse VLM real-pet verification conclusion first (avoids false hits on explanatory mentions)."""
    if not note:
        return orig_label
    tail = note
    m = re.search(r"(?:答案是|结论是|回答是|因此[，,]?\s*答案[是为]?)[：:\s\*]*([^\n]+)", note)
    if m:
        tail = m.group(1)
    else:
        lines = [ln.strip() for ln in note.splitlines() if ln.strip()]
        if lines:
            tail = lines[-1]
    if re.search(r"非宠物|涂鸦|图画|绘画|海报|雕像|玩偶|假猫|假狗", tail):
        return "none"
    if "活狗" in tail or ("狗" in tail and "猫" not in tail):
        return "dog"
    if "活猫" in tail or ("猫" in tail and "狗" not in tail):
        # Guard against low-conf tiny YOLO dog mis-flipped to cat by 64-token VLM
        if orig_label == "dog" and det_score >= 0.30:
            return "dog"
        return "cat"
    if re.search(r"非宠物|墙上的涂鸦|壁画|绘画属于非宠物", note):
        return "none"
    if "真实的狗" in note or "一只狗" in note or "小狗" in note:
        return "dog"
    if "真实的猫" in note or "黑猫" in note:
        return "cat" if orig_label == "cat" else orig_label
    return orig_label


def fuse_person_attributes(
    clip_attrs: dict,
    vlm_attrs: dict,
    spatial_items: dict,
    vlm_carry_checks: dict,
    probe_scores: dict = None,
):
    """Fuse multi-modal per-person signals into calibrated probabilities bound strictly to ONE person_id.

    Signals fused:
      - Upper/lower color: VLM single-person crop + CLIP-d-extend crop + Interior HSV (with low-color veto)
      - Hat / Glasses: 15.7 KiB PA-100K Linear Probe (0.05ms) + Calibrated CLIP zero-shot + VLM body
      - Gender / Age: Calibrated CLIP-d-extend + VLM body (supports soft hedged pairs)
      - Carrying: YOLO spatial ownership + neutral A/B/C VLM carry check + CLIP carry margin
    """
    fused = {}
    has_vlm = bool(vlm_attrs)
    pr = probe_scores or {}
    has_probe = bool(pr)

    # 1. Upper & Lower Color calibrated probabilities (0..1 per color)
    clip_col_floor = 0.135
    w_v_col = 0.48
    for part in ("upper", "lower"):
        clip_scores = dict(clip_attrs.get(f"{part}_scores", {}))
        vlm_c = (vlm_attrs or {}).get(part, "unknown")
        probs = {}
        all_colors = set(clip_scores.keys()) | ({vlm_c} if vlm_c != "unknown" else set())
        for c in all_colors:
            cp = float(clip_scores.get(c, 0.0))
            if has_vlm and vlm_c != "unknown":
                vp = 1.0 if c == vlm_c else 0.0
                # If BOTH CLIP and Interior HSV strongly disagree with VLM color (<13.5%), dampen VLM!
                wv = 0.28 if (vp > 0 and cp < clip_col_floor) else w_v_col
                probs[c] = round(wv * vp + (1.0 - wv) * cp, 4)
            else:
                probs[c] = round(cp, 4)
        best_c = max(probs, key=probs.get) if probs else "unknown"
        fused[f"{part}_probs"] = probs
        fused[part] = best_c if (probs.get(best_c, 0.0) >= 0.25) else "unknown"

    # 2. Hat probability (0..1): 3-signal fusion (PA-100K Linear Probe + CLIP zero-shot + VLM)
    hm = float(clip_attrs.get("hat_margin", 0.0))
    hat_clip_p = 1.0 / (1.0 + math.exp(-36.0 * (hm + 0.040)))
    vlm_hat = (vlm_attrs or {}).get("hat")
    pr_hat = float(pr["hat"]) if "hat" in pr else None
    if has_probe and pr_hat is not None:
        if has_vlm and vlm_hat is not None:
            if vlm_hat is True and hm < -0.055 and pr_hat < 0.45:
                hat_p = 0.55 * pr_hat + 0.45 * hat_clip_p
            else:
                hat_p = 0.42 * pr_hat + 0.33 * (1.0 if vlm_hat else 0.0) + 0.25 * hat_clip_p
        else:
            hat_p = 0.55 * pr_hat + 0.45 * hat_clip_p
    else:
        if has_vlm and vlm_hat is not None:
            hat_p = (0.25 + 0.75 * hat_clip_p) if (vlm_hat is True and hm < -0.058) else (0.38 * (1.0 if vlm_hat else 0.0) + 0.62 * hat_clip_p)
        else:
            hat_p = hat_clip_p
    fused["hat_prob"] = round(float(min(1.0, hat_p)), 4)
    fused["hat"] = fused["hat_prob"] >= 0.50

    # 3. Glasses probability (0..1): 3-signal fusion (PA-100K Linear Probe AUC=0.88 + VLM + CLIP)
    gm = float(clip_attrs.get("glasses_margin", 0.0))
    gl_clip_p = 1.0 / (1.0 + math.exp(-36.0 * (gm + 0.022)))
    vlm_gl = (vlm_attrs or {}).get("glasses")
    pr_gl = float(pr["glasses"]) if "glasses" in pr else None
    if has_probe and pr_gl is not None:
        if has_vlm and vlm_gl is not None:
            gl_p = 0.52 * pr_gl + 0.36 * (1.0 if vlm_gl else 0.0) + 0.12 * gl_clip_p
        else:
            gl_p = 0.72 * pr_gl + 0.28 * gl_clip_p
    else:
        gl_p = (0.52 * (1.0 if vlm_gl else 0.0) + 0.48 * gl_clip_p) if (has_vlm and vlm_gl is not None) else gl_clip_p
    fused["glasses_prob"] = round(float(gl_p), 4)
    fused["glasses"] = fused["glasses_prob"] >= 0.52

    # 4. Gender probability (male_prob in 0..1; female_prob = 1 - male_prob)
    m_clip_p = 1.0 / (1.0 + math.exp(-32.0 * (float(clip_attrs.get("gender_margin", 0.0)) - 0.020)))
    vlm_g = (vlm_attrs or {}).get("gender", "unknown")
    if has_vlm and vlm_g in ("male", "female"):
        m_p = 0.55 * (1.0 if vlm_g == "male" else 0.0) + 0.45 * m_clip_p
    else:
        m_p = m_clip_p
    fused["male_prob"] = round(float(m_p), 4)
    fused["female_prob"] = round(float(1.0 - m_p), 4)
    fused["gender"] = "male" if m_p >= 0.54 else ("female" if m_p <= 0.46 else "unknown")

    # 5. Age probabilities (CLIP 82% authority + VLM 18% refinement; guards against VLM elderly hallucinations)
    age_clip = dict(clip_attrs.get("age_scores", {}))
    vlm_age = (vlm_attrs or {}).get("age", "unknown")
    age_probs = {}
    for a in ("child", "young", "middle", "elderly"):
        cp = float(age_clip.get(a, 0.0))
        if has_vlm and vlm_age != "unknown":
            if vlm_age == a:
                vp = 1.0
            elif vlm_age == "young_middle" and a in ("young", "middle"):
                vp = 0.50
            elif vlm_age == "middle_elderly" and a in ("middle", "elderly"):
                vp = 0.50
            elif {vlm_age, a} == {"middle", "elderly"}:
                vp = 0.35
            elif {vlm_age, a} == {"young", "middle"}:
                vp = 0.20
            else:
                vp = 0.0
            wa = 0.15 if (a == "elderly" and vp >= 0.45 and cp < 0.28) else 0.18
            age_probs[a] = round(wa * vp + (1.0 - wa) * cp, 4)
        else:
            age_probs[a] = round(cp, 4)
    best_age = max(age_probs, key=age_probs.get) if age_probs else "unknown"
    fused["age_probs"] = age_probs
    fused["age"] = best_age

    # 6. Person-Item Carrying probabilities (strictly per person_id!)
    carry_probs = {}
    vlm_carrying = set((vlm_attrs or {}).get("carrying", []))
    c_margins = clip_attrs.get("carry_margins", {})
    holding_phone = "phone" in spatial_items and spatial_items["phone"]["relation"] == "strong"

    for itype in ("backpack", "handbag", "umbrella", "phone", "laptop"):
        sp = spatial_items.get(itype)
        vlm_chk = vlm_carry_checks.get(itype)  # True / False / None
        c_margin = float(c_margins.get(itype, -0.05))
        clip_carry_p = 1.0 / (1.0 + math.exp(-26.0 * (c_margin - 0.035)))

        # Do NOT let 64-token full-body VLM veto a strong high-conf YOLO phone/laptop overlap!
        if itype == "phone" and sp is not None and sp["relation"] == "strong" and sp["det_score"] >= 0.32:
            vlm_chk = None
        if itype == "laptop" and sp is not None and sp["relation"] == "strong" and sp["det_score"] >= 0.45:
            vlm_chk = None

        if vlm_chk is False:
            # High-conf borderline laptop directly in front of hands (person NOT busy on phone)
            if itype == "laptop" and sp is not None and sp["det_score"] >= 0.85 and sp["score"] >= 0.55 and not holding_phone:
                prob = 0.72
            else:
                prob = min(0.15, 0.15 * clip_carry_p)
        elif sp is not None and sp["relation"] == "strong":
            base = 0.78 + 0.22 * min(1.0, sp["score"])
            if vlm_chk is True or itype in vlm_carrying:
                base = min(0.99, base + 0.08)
            prob = base
        elif sp is not None and sp["relation"] == "borderline":
            if vlm_chk is True:
                if itype == "backpack":
                    prob = 0.84 if (sp["score"] >= 0.42 or c_margin >= 0.02) else 0.35
                elif itype == "handbag":
                    prob = 0.84 if (sp["score"] >= 0.35 or c_margin >= 0.02 or itype in vlm_carrying) else 0.38
                elif itype == "umbrella":
                    prob = 0.86 if (sp["score"] >= 0.32 or c_margin >= 0.0) else 0.35
                elif itype == "laptop":
                    prob = 0.35 if holding_phone else (0.86 if sp["score"] >= 0.50 else 0.45)
                else:
                    prob = 0.85
            elif itype in vlm_carrying:
                prob = 0.75
            else:
                prob = 0.50 * sp["score"] + 0.50 * clip_carry_p
        else:
            # YOLO missed the item box -> recover ONLY large items (never hallucinated phones!)
            if itype == "laptop" and itype in vlm_carrying and c_margin >= -0.02:
                prob = 0.80
            elif itype in vlm_carrying and itype in ("backpack", "handbag"):
                prob = 0.74 + 0.18 * clip_carry_p
            elif c_margin >= 0.060 and itype in ("backpack", "handbag"):
                prob = 0.60 * clip_carry_p
            else:
                prob = 0.20 * clip_carry_p

        carry_probs[itype] = round(float(prob), 4)

    fused["carry_probs"] = carry_probs
    fused["carrying"] = [k for k, v in carry_probs.items() if v >= 0.56]
    return fused


class StructuredEventIndexer:
    """Indexes one image or multi-frame event into structured objects, persons, and multi-granularity vectors."""

    def __init__(
        self,
        yolo_detector,
        clip_backend,
        prober,
        vlm_runner=None,
        *,
        enable_vlm_boundary=False,
        enable_vlm_person=False,
        enable_vlm_head=False,
        linear_probe=None,
    ):
        self.yolo = yolo_detector
        self.clip = clip_backend
        self.prober = prober
        self.vlm = vlm_runner
        self.enable_vlm_boundary = bool(enable_vlm_boundary and vlm_runner is not None)
        self.enable_vlm_person = bool(enable_vlm_person and vlm_runner is not None)
        self.enable_vlm_head = bool(enable_vlm_head and vlm_runner is not None)
        self.linear_probe = None if linear_probe is False else (linear_probe if linear_probe is not None else PersonAttrLinearProbe())

    def _vlm_verify_pet(self, rgb, det):
        # Wide environmental context (0.65 pad) lets VLM see mural walls / picture frames / statues!
        pad = 0.65 if det.get("rel_area", 0.1) < 0.15 else 0.30
        crop = make_crop_bytes(rgb, det["bbox"], pad_x=pad, pad_top=pad, pad_bot=pad, fmt="PNG")
        try:
            ans = self.vlm.ask(crop, VLM_PET_VERIFY_PROMPT).get("answer", "").strip()
        except Exception:
            return det["label"], ""
        return parse_pet_vlm_note(det["label"], float(det["score"]), ans), ans

    def _vlm_verify_twowheel(self, rgb, det):
        crop = make_crop_bytes(rgb, det["bbox"], pad_x=0.22, pad_top=0.22, pad_bot=0.22, fmt="PNG")
        try:
            ans = self.vlm.ask(crop, VLM_TWOWHEEL_PROMPT).get("answer", "").strip()
        except Exception:
            return "fuel_motorcycle", ""
        if "燃油" in ans or ("摩托" in ans and "电动自行车" not in ans):
            return "fuel_motorcycle", ans
        if "电动自行车" in ans or "自行车" in ans or "单车" in ans or "脚踏" in ans or ("电动" in ans and "摩托" not in ans):
            return "e_bike", ans
        return "fuel_motorcycle", ans

    def _vlm_verify_carrying(self, rgb, person_box, item_box, item_type):
        # Union crop of person + item so VLM sees exact physical contact/holding relation
        ub = [
            min(person_box[0], item_box[0]),
            min(person_box[1], item_box[1]),
            max(person_box[2], item_box[2]),
            max(person_box[3], item_box[3]),
        ]
        crop = make_crop_bytes(rgb, ub, pad_x=0.10, pad_top=0.10, pad_bot=0.08, fmt="PNG")
        if item_type == "laptop":
            prompt = VLM_LAPTOP_VERIFY_PROMPT
        else:
            prompt = VLM_CARRY_VERIFY_PROMPT.format(item_cn=ITEM_CN.get(item_type, item_type))
        try:
            ans = self.vlm.ask(crop, prompt).get("answer", "").strip()
        except Exception:
            return None, ""
        up = ans.upper().lstrip()
        # Clean 3-way A/B/C parsing (zero 1B Yes-bias!)
        if up.startswith("B") or up.startswith("C") or "B." in up[:12] or "C." in up[:12]:
            return False, ans
        if up.startswith("A") or "A." in up[:12]:
            return True, ans
        if any(w in ans for w in ("放在地上", "放在地面", "放在桌上", "闲置", "固定立", "并未", "没有此物", "没有该物", "没有电脑")):
            return False, ans
        if any(w in ans for w in ("正在用", "正在操作", "正在使用", "亲手拿着", "背在肩上", "撑着", "抱着")):
            return True, ans
        return None, ans

    def index_event(self, event_id, frames, primary_path=None):
        """Index one event (1 or more frames). Returns structured JSON dict + numpy vectors."""
        t0 = time.monotonic()
        frame_list = list(frames) if frames else [primary_path]
        best_idx, sharpness, shot_metrics = select_best_shot(frame_list, detector=self.yolo if len(frame_list) > 1 else None)
        best_path = frame_list[best_idx]

        # 1. Run YOLO26s-640 on Best-Shot frame (and merge high-conf detections across frames if multi-frame)
        dets, width, height = self.yolo.detect(best_path, conf_thresh=0.18, commercial_only=True)
        with Image.open(best_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")

        # 2. Full-frame CLIP embedding (fallback for open-vocabulary queries)
        frame_vec = _unit(self.clip.image(best_path))

        # 3. Verify & build structured scene objects + category flags
        objects = []
        vlm_boundary_calls = 0
        cat_score = 0.0
        dog_score = 0.0
        car_bus_truck_score = 0.0
        fuel_moto_score = 0.0
        bicycle_score = 0.0
        ebike_score = 0.0
        present_items = {}  # item_type -> max det score

        ITEM_LABELS = {"backpack": "backpack", "handbag": "handbag", "umbrella": "umbrella", "cell phone": "phone", "laptop": "laptop"}

        for d in dets:
            lbl = d["label"]
            sc = float(d["score"])
            obj = dict(d)
            obj["verified_label"] = lbl

            if lbl in ("car", "bus", "truck"):
                if sc >= 0.24:
                    car_bus_truck_score = max(car_bus_truck_score, sc)
            elif lbl == "bicycle":
                if sc >= 0.24:
                    bicycle_score = max(bicycle_score, sc)
            elif lbl == "motorcycle":
                if sc >= 0.25:
                    # High-conf YOLO motorcycle (>=0.78) is reliably a motor vehicle; only VLM-disambiguate ambiguous lower-conf two-wheelers (0.30..0.78)
                    if self.enable_vlm_boundary and 0.30 <= sc < 0.78 and d["rel_area"] >= 0.015:
                        subtype, v_ans = self._vlm_verify_twowheel(rgb, d)
                        vlm_boundary_calls += 1
                        obj["verified_label"] = subtype
                        obj["vlm_note"] = v_ans[:80]
                        if subtype == "e_bike":
                            ebike_score = max(ebike_score, sc)
                        else:
                            fuel_moto_score = max(fuel_moto_score, sc)
                    else:
                        fuel_moto_score = max(fuel_moto_score, sc)
            elif lbl in ("cat", "dog"):
                if sc >= 0.22:
                    # Borderline confidence (<0.84) OR small area (<0.05) -> VLM real-pet verification!
                    if self.enable_vlm_boundary and (sc < 0.84 or d["rel_area"] < 0.05):
                        ver, v_ans = self._vlm_verify_pet(rgb, d)
                        vlm_boundary_calls += 1
                        obj["verified_label"] = ver
                        obj["vlm_note"] = v_ans[:80]
                        if ver == "cat":
                            cat_score = max(cat_score, max(sc, 0.72))
                        elif ver == "dog":
                            dog_score = max(dog_score, max(sc, 0.72))
                    else:
                        if lbl == "cat":
                            cat_score = max(cat_score, sc)
                        else:
                            dog_score = max(dog_score, sc)
            elif lbl in ITEM_LABELS:
                itype = ITEM_LABELS[lbl]
                if sc >= 0.22:
                    present_items[itype] = max(present_items.get(itype, 0.0), sc)

            objects.append(obj)

        # 4. Extract clean deduplicated persons + spatial item ownership
        person_dets = filter_person_boxes(dets, width, height)
        per_person_spatial, unowned_items = bind_items_to_persons(dets, person_dets, frame_width=width)

        persons_out = []
        person_vecs = []
        head_vecs = []
        vlm_person_calls = 0

        for pidx, pdet in enumerate(person_dets):
            pb = pdet["bbox"]
            # Crop single person + zoomed head
            body_bytes = make_crop_bytes(rgb, pb, pad_x=0.10, pad_top=0.08, pad_bot=0.05, top_frac=1.0, fmt="JPEG")
            head_bytes = make_crop_bytes(rgb, pb, pad_x=0.08, pad_top=0.10, pad_bot=0.0, top_frac=0.40, fmt="JPEG")

            body_vec = _encode_bytes_clip(self.clip, body_bytes)
            head_vec = _encode_bytes_clip(self.clip, head_bytes)
            upper_hsv, lower_hsv = analyze_garment_colors(rgb, pb)
            clip_attrs = self.prober.score_person(body_vec, head_vec, upper_hsv, lower_hsv)
            probe_scores = self.linear_probe.score(body_vec, head_vec) if self.linear_probe else {}

            spatial_map = per_person_spatial[pidx]
            vlm_carry_checks = {}
            frame_area = max(1.0, float(width * height))
            if self.enable_vlm_boundary:
                for itype, sp in spatial_map.items():
                    ob_rel_area = box_area(sp["box"]) / frame_area
                    # Skip VLM check on strong high-conf phone/laptop boxes (tiny phones vanish in 64-token VLM)
                    if itype == "phone" and sp["relation"] == "strong" and sp["det_score"] >= 0.32:
                        continue
                    if itype == "laptop" and sp["relation"] == "strong" and sp["det_score"] >= 0.45:
                        continue
                    # Verify borderline spatial items, low-conf/tiny YOLO boxes, or umbrella/laptop (HN3!)
                    if (
                        sp["relation"] == "borderline"
                        or sp["det_score"] < 0.48
                        or ob_rel_area < 0.003
                        or itype in ("umbrella", "laptop")
                    ):
                        chk, _ = self._vlm_verify_carrying(rgb, pb, sp["box"], itype)
                        vlm_boundary_calls += 1
                        if chk is not None:
                            vlm_carry_checks[itype] = chk

            vlm_attrs = None
            vlm_attrs_body = None
            raw_vlm_body = raw_vlm_head = ""
            if self.enable_vlm_person and pdet["rel_area"] >= 0.015:
                try:
                    raw_vlm_body = self.vlm.ask(
                        make_crop_bytes(rgb, pb, pad_x=0.12, pad_top=0.10, pad_bot=0.06, top_frac=1.0, fmt="PNG"),
                        VLM_PERSON_BODY_PROMPT,
                    ).get("answer", "")
                    vlm_person_calls += 1
                except Exception:
                    raw_vlm_body = ""
                vlm_attrs_body = parse_vlm_person_answer(raw_vlm_body, "")
                if self.enable_vlm_head and pdet["rel_area"] >= 0.020:
                    try:
                        raw_vlm_head = self.vlm.ask(
                            make_crop_bytes(rgb, pb, pad_x=0.08, pad_top=0.12, pad_bot=0.0, top_frac=0.38, fmt="PNG"),
                            VLM_HEAD_DETAIL_PROMPT,
                        ).get("answer", "")
                        vlm_person_calls += 1
                    except Exception:
                        raw_vlm_head = ""
                vlm_attrs = parse_vlm_person_answer(raw_vlm_body, raw_vlm_head)
                c_margins = clip_attrs.get("carry_margins", {})
                for c_it in vlm_attrs.get("carrying", []):
                    if c_it == "laptop" and float(c_margins.get("laptop", -0.1)) < -0.02:
                        continue
                    if c_it in ("laptop", "backpack", "handbag", "umbrella"):
                        present_items[c_it] = max(present_items.get(c_it, 0.0), 0.72)

            fused = fuse_person_attributes(clip_attrs, vlm_attrs, spatial_map, vlm_carry_checks, probe_scores=probe_scores)
            persons_out.append({
                "person_id": pidx,
                "bbox": pb,
                "norm_bbox": pdet["norm_bbox"],
                "det_score": pdet["score"],
                "rel_area": pdet["rel_area"],
                "upper_hsv": upper_hsv,
                "lower_hsv": lower_hsv,
                "clip_attrs": clip_attrs,
                "probe_scores": probe_scores,
                "vlm_attrs": vlm_attrs,
                "vlm_attrs_body": vlm_attrs_body,
                "vlm_raw_body": raw_vlm_body[:220],
                "vlm_raw_head": raw_vlm_head[:160],
                "spatial_items": spatial_map,
                "vlm_carry_checks": vlm_carry_checks,
                "fused": fused,
            })
            person_vecs.append(body_vec)
            head_vecs.append(head_vec)

        record = {
            "event_id": event_id,
            "best_frame": best_path,
            "best_frame_index": best_idx,
            "sharpness": round(sharpness, 2),
            "width": width,
            "height": height,
            "scene_scores": {
                "car_bus_truck": round(car_bus_truck_score, 4),
                "motor_vehicle": round(max(car_bus_truck_score, fuel_moto_score), 4),
                "fuel_motorcycle": round(fuel_moto_score, 4),
                "bicycle": round(bicycle_score, 4),
                "e_bike": round(ebike_score, 4),
                "non_motor_vehicle": round(max(bicycle_score, ebike_score), 4),
                "cat": round(cat_score, 4),
                "dog": round(dog_score, 4),
                "pet": round(max(cat_score, dog_score), 4),
            },
            "present_items": {k: round(v, 4) for k, v in present_items.items()},
            "unowned_items": unowned_items,
            "objects": [
                {k: o[k] for k in ("label", "verified_label", "vlm_note", "score", "bbox", "rel_area") if k in o}
                for o in objects if o["score"] >= 0.20
            ],
            "persons": persons_out,
            "index_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "vlm_boundary_calls": vlm_boundary_calls,
            "vlm_person_calls": vlm_person_calls,
        }
        vectors = {
            "frame_vec": frame_vec,
            "person_vecs": person_vecs,
            "head_vecs": head_vecs,
        }
        return record, vectors
