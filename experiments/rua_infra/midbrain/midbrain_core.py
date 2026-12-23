"""Engine-Agnostic Level 1.5 Causal Midbrain (`Level15Midbrain`).

Bridges System 2 natural-language intent and System 1 physical skills across
any simulation or game engine (MuJoCo ``Sai001WorkshopEnv``, Bevy
``bevy_bridge.py``, Godot) strictly via ``obs`` dicts and
``CharacterCapabilityManifest``.

Key architectural properties (`Docs/rua_v2_neo.md`, `Docs/rua_v2_related_work.md`):
1. **Two Transparent Backends** (`mode="live_model" | "local_rule"`):
   - ``live_model``: non-blocking ``AsyncOpenAIClient`` (shared-weight dual use
     for intent parsing + multi-candidate selection), strict ``task_epoch``
     verification on reply arrival, zero fake tokens, zero silent fallback.
   - ``local_rule``: full-strength deterministic bilingual (ZH/EN) intent parser,
     spatial/attribute candidate scorer, and ``SEER`` state-change monitor with
     equal recovery and replanning authority.
2. **Preemptible Action Lifecycle (`FlashRUA` + `SEER`)**:
   - Synchronous ``task_epoch`` increment on new instruction, pause, or manual
     takeover; late replies from old epochs are dropped and counted.
   - Mid-grasp pause/mind-change emits ``PAUSE_HOLD`` (preserving grip, zero drop),
     distinct from ``CANCEL_RELEASE``.
   - Detects mid-approach target displacement (``> 0.06 m``), path blockage,
     dock timeout, grasp failure, bay full, unclampable ``< 30 mm`` geometry,
     and persistent mechanical faults with bounded retries (``max_retries=1``).
3. **Causal Intervention / Ablation Modes (`Fast Plans, Faithful Actions`)**:
   - ``ablation="none" | "shuffle_feasible_candidates" | "bypass_first_candidate" | "mask_instruction"``.
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
import math
import random
import re
import time
from typing import Any, Mapping, Sequence

from ..core.protocol import (
    BackendUnavailableError,
    CandidateAction,
    CharacterCapabilityManifest,
    ContainmentState,
    MidbrainDecision,
    PerceivedEntity,
    TaskIntentPlan,
    TaskSubgoal,
)
from .async_llm_client import (
    AsyncOpenAIClient,
    CandidateSelectReply,
    IntentParseReply,
    ModelOutputParseError,
    encode_rgb_to_b64_jpeg,
)
from .capability_filter import (
    REJECT_ALREADY_IN_BAY,
    REJECT_BAY_FULL,
    REJECT_FORBIDDEN_BY_INTENT,
    REJECT_NOT_IN_BAY,
    REJECT_NOT_VISIBLE_OCCLUDED,
    REJECT_NO_UNLOAD_SKILL,
    REJECT_POSE_UNKNOWN,
    REJECT_UNCLAMPABLE_BELOW_30MM,
    _APPROACH_OPS,
    _UNLOAD_OPS,
    CapabilityCandidateGenerator,
    _extract_containment,
    _resolve_occupied_slots,
    resolve_forbidden_entity_ids,
)

VALID_MODES = frozenset({"local_rule", "live_model"})
VALID_ABLATIONS = frozenset(
    {
        "none",
        "shuffle_feasible_candidates",
        "bypass_first_candidate",
        "mask_instruction",
    }
)

# Manipulation phases where the robot itself is moving the grasped object
_IN_HAND_MANIP_PHASES = frozenset(
    {
        "GRASPING",
        "LIFTING",
        "LIFT",
        "CARRYING",
        "TRANSPORT",
        "LOWERING_TO_BAY",
        "DEPOSITING",
        "STOWING",
        "CLAMPING",
        "RELEASING",
        "SECURED",
        "UNCLAMP_WAIT",
        "UNCLAMP_DESCEND",
        "BAY_GRASP",
        "BAY_LIFT",
        "UNLOAD_SWING",
        "TARGET_RELEASE",
        "RETRACT",
        "UNLOADING",
        "PLACED",
    }
)

_TERMINAL_FAILURE_STATUSES = frozenset(
    {
        "FAILED",
        "ABORTED_SAFETY",
        "SAFE_HOLD",
        "PREEMPTED_BY_SAFETY",
    }
)

# Bilingual lexicons for compositional rule parsing & query matching.
# Dynamically augmented by entities present in `obs["entities"]` so adding a
# new prop/kind requires zero changes here.
_KIND_SYNONYMS: dict[str, tuple[str, ...]] = {
    "Bottle": ("小瓶", "瓶子", "水瓶", "药瓶", "瓶", "bottle", "bottles", "flask", "vial"),
    "Ball": ("小球", "圆球", "球体", "球", "ball", "balls", "sphere"),
    "Bin": ("收纳盒", "收纳箱", "储物盒", "储物箱", "盒子", "箱子", "bin", "bins", "storage_bin", "storage bin", "box", "crate", "tub"),
    "Rod": ("细杆", "铁杆", "木杆", "圆杆", "杆子", "细棒", "棒", "杆", "rod", "rods", "thin rod", "thinrod", "stick", "bar"),
}

# Ordered longest-first so compound cap/surface tags match before single color words
_COLOR_TAG_SYNONYMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("purple_cap", ("紫色瓶盖", "紫瓶盖", "紫盖", "purple cap", "purple_cap", "purple-cap")),
    ("yellow_cap", ("黄色瓶盖", "黄瓶盖", "黄盖", "yellow cap", "yellow_cap", "yellow-cap")),
    (
        "yellow_top",
        (
            "黄色表面",
            "黄表面",
            "黄色顶面",
            "黄顶",
            "黄色台面",
            "黄色平台",
            "黄平台",
            "黄色台子",
            "黄台子",
            "黄盖方砖",
            "黄顶方砖",
            "yellow surface",
            "yellow top",
            "yellow platform",
            "yellow stand",
            "yellow_top",
        ),
    ),
    ("yellow", ("黄色", "黄", "yellow")),
    ("purple", ("紫色", "紫", "purple", "violet")),
    ("white", ("白色", "瓷白", "白", "white", "porcelain")),
    ("paper", ("纸色", "米色", "浅褐", "牛皮", "纸", "paper", "beige", "tan", "brown")),
    ("red", ("红色", "红", "red")),
    ("green", ("绿色", "绿", "green")),
    ("blue", ("蓝色", "蓝", "blue")),
)

_DEST_SURFACE_NOUNS: tuple[str, ...] = (
    "平台",
    "台子",
    "方砖",
    "台面",
    "表面",
    "platform",
    "stand",
    "pedestal",
    "brick",
    "surface",
)

_SPATIAL_SYNONYMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nearest", ("离你最近", "最近的", "最近", "靠近你", "nearest", "closest", "nearby")),
    ("farthest", ("离你最远", "最远的", "最远", "farthest", "furthest")),
    ("left", ("最左边", "左边", "左侧", "最左", "leftmost", "on the left", "left")),
    ("right", ("最右边", "右边", "右侧", "最右", "rightmost", "on the right", "right")),
    ("heaviest", ("最重", "重一点", "heaviest", "heavier")),
    ("lightest", ("最轻", "轻一点", "lightest", "lighter")),
)

_ZONE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "blue_bay",
        (
            "蓝色货仓",
            "蓝色货舱",
            "蓝货仓",
            "蓝货舱",
            "蓝仓",
            "货仓",
            "货舱",
            "储物仓",
            "储物舱",
            "后备箱",
            "车斗",
            "背箱",
            "blue bay",
            "blue cargo bay",
            "cargo bay",
            "bay",
        ),
    ),
)

_UNLOAD_MARKERS: tuple[str, ...] = (
    "取出来",
    "拿出来",
    "放出来",
    "倒出来",
    "取出",
    "拿出",
    "卸货",
    "卸载",
    "卸下",
    "从蓝色货仓",
    "从蓝色货舱",
    "从货仓",
    "从货舱",
    "从后备箱",
    "从储物仓",
    "从储物舱",
    "从车斗",
    "从背箱",
    "蓝色货仓里",
    "蓝色货舱里",
    "货仓里",
    "货舱里",
    "后备箱里",
    "储物仓里",
    "储物舱里",
    "车斗里",
    "背箱里",
    "remove from the bay",
    "remove from bay",
    "take out",
    "from the bay",
    "from bay",
    "unload",
)

_SOURCE_BAY_STRIP_PATTERNS: tuple[str, ...] = (
    "从蓝色货仓里",
    "从蓝色货舱里",
    "从蓝色货仓",
    "从蓝色货舱",
    "从货仓里",
    "从货舱里",
    "从后备箱里",
    "从储物仓里",
    "从储物舱里",
    "从车斗里",
    "从背箱里",
    "从货仓",
    "从货舱",
    "从后备箱",
    "从储物仓",
    "从储物舱",
    "从车斗",
    "从背箱",
    "蓝色货仓里",
    "蓝色货舱里",
    "货仓里",
    "货舱里",
    "后备箱里",
    "储物仓里",
    "储物舱里",
    "车斗里",
    "背箱里",
    "remove from the bay",
    "remove from bay",
    "from the bay",
    "from bay",
)

_UNLOAD_DEST_SPLIT_RE = re.compile(
    r"(?:放入|放到|放在|放回|置于|\bon top of\b|\bonto\b|\bto the\b)",
    flags=re.IGNORECASE,
)

_FLOOR_DEST_MARKERS: tuple[str, ...] = (
    "前方地面",
    "地板上",
    "地面上",
    "地上",
    "地面",
    "地板",
    "floor",
    "ground",
)

_NEGATION_MARKERS: tuple[str, ...] = (
    "别动",
    "别碰",
    "不要动",
    "不要碰",
    "不能碰",
    "不能动",
    "先别拿",
    "别拿",
    "不要拿",
    "不要收",
    "别收",
    "禁止",
    "勿碰",
    "勿动",
    "don't touch",
    "do not touch",
    "never touch",
    "don't move",
    "do not move",
    "don't pick",
    "do not pick",
    "don't grab",
    "do not grab",
    "skip",
    "avoid",
    "leave",
    "cancel",
)

_PAUSE_MARKERS: tuple[str, ...] = (
    "停一下",
    "停在这儿",
    "停在这",
    "停住",
    "暂停",
    "先停",
    "等我",
    "原地等",
    "保持不动",
    "停下",
    "pause",
    "stop",
    "hold",
    "freeze",
    "wait here",
    "wait for me",
    "stay here",
)

_CANCEL_RELEASE_MARKERS: tuple[str, ...] = (
    "松爪",
    "松开",
    "放下",
    "扔掉",
    "取消并松开",
    "drop it",
    "release",
    "let go",
    "cancel and release",
)

_ROUGH_TRANSPORT_MARKERS: tuple[str, ...] = (
    "崎岖",
    "颠簸",
    "越障",
    "锁紧运输",
    "锁紧",
    "夹紧运输",
    "rough terrain",
    "rough transport",
    "rough",
    "locked transport",
    "clamped transport",
    "clamped",
    "secure transport",
)


def _contains_token(text_l: str, token: str) -> bool:
    """Word-boundary aware match for ASCII tokens, substring match for CJK."""
    tok = token.lower()
    if tok.isascii() and tok.replace("_", "").replace("-", "").isalnum():
        return re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", text_l) is not None
    return tok in text_l


def _has_bay_zone_phrase(text: str) -> bool:
    tl = text.lower()
    for _, patterns in _ZONE_PATTERNS:
        if any(pat.lower() in tl for pat in patterns):
            return True
    return False


def _extract_dest_surface_constraints(
    right_raw: str,
    known_entities: Sequence[PerceivedEntity] = (),
) -> tuple[str, list[str]]:
    """Extract ``(dest_zone, place_on_constraints)`` from a destination phrase."""
    dest_zone = "floor"
    dest_constraints: list[str] = []
    if not right_raw or any(_contains_token(right_raw.lower(), m) for m in _FLOOR_DEST_MARKERS):
        return dest_zone, dest_constraints
    d_kinds, d_ids, d_colors, _ = _extract_entities_mentioned(
        right_raw, known_entities=known_entities
    )
    if (
        not d_kinds
        and not d_ids
        and "yellow_top" not in d_colors
        and any(_contains_token(right_raw.lower(), sn) for sn in _DEST_SURFACE_NOUNS)
    ):
        d_kinds.append("Bin")
    for did in d_ids:
        dest_constraints.append(f"place_on:{did}")
    for dc in d_colors:
        dest_constraints.append(f"place_on:{dc}")
    for dk in d_kinds:
        dest_constraints.append(f"place_on:{dk}")
    if dest_constraints:
        dest_zone = "_".join(c.split(":", 1)[1] for c in dest_constraints)
    return dest_zone, dest_constraints


def _source_entity_is_in_bay(
    src_kinds: Sequence[str],
    src_ids: Sequence[str],
    src_colors: Sequence[str],
    known_entities: Sequence[PerceivedEntity],
) -> bool:
    """Return True if a perceived entity matching the source description is already in bay."""
    if not known_entities:
        return False
    kinds_l = {k.lower() for k in src_kinds}
    ids_l = {i.lower() for i in src_ids}
    colors_l = [c.lower() for c in src_colors]
    matched_in_bay = False
    matched_on_floor = False
    for ent in known_entities:
        aff = ent.affordance
        if ids_l and aff.entity_id.lower() not in ids_l:
            continue
        if kinds_l and aff.kind.lower() not in kinds_l:
            continue
        if colors_l and not all(
            _entity_matches_color_tag(aff.color_tags, aff.display_label, aff.entity_id, c)
            for c in colors_l
        ):
            continue
        if ent.in_bay_slot is not None:
            matched_in_bay = True
        else:
            matched_on_floor = True
    return matched_in_bay and not matched_on_floor


def _format_plan_summary(plan: TaskIntentPlan) -> str:
    """Format a concise bilingual summary of a VLM/rule ``TaskIntentPlan``."""
    if not plan.subgoals:
        return f"VLM 计划: {plan.on_complete}"
    steps = [
        f"{sg.op}({sg.target_query}→{sg.target_zone})"
        for sg in plan.subgoals
    ]
    return f"VLM 规划 {len(plan.subgoals)} 步: " + " → ".join(steps)


def _infer_entity_shape(kind: str, size_m: Sequence[float]) -> str:
    kl = kind.strip().lower()
    if kl == "bottle":
        return "cylinder"
    if kl == "ball":
        return "sphere"
    if kl == "bin":
        return "open_box_platform"
    if kl == "rod":
        return "thin_cylinder"
    if len(size_m) == 3 and min(float(size_m[0]), float(size_m[1])) > 0 and max(float(v) for v in size_m) > 3.0 * min(float(size_m[0]), float(size_m[1])):
        return "rod"
    return kl or "object"


def _strip_zone_phrases(clause: str) -> tuple[str, str]:
    """Extract target_zone and return text with zone phrases removed.

    Crucial so ``蓝色货仓`` / ``blue bay`` sets ``target_zone="blue_bay"``
    without polluting object color tags with ``"blue"``.
    """
    zone = "blue_bay"
    cleaned = clause
    for zname, patterns in _ZONE_PATTERNS:
        for pat in patterns:
            if pat.lower() in cleaned.lower():
                zone = zname
                cleaned = re.sub(re.escape(pat), " ", cleaned, flags=re.IGNORECASE)
    return zone, cleaned


def _extract_entities_mentioned(
    text: str,
    known_entities: Sequence[PerceivedEntity] = (),
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Extract ``(kinds, entity_ids, color_tags, spatial_mods)`` from a clause."""
    text_l = text.lower()
    work_l = text_l

    entity_ids: list[str] = []
    kinds: list[str] = []
    color_tags: list[str] = []
    spatial_mods: list[str] = []

    # 1. Dynamic entity IDs & dynamic kinds from current scene (zero-config extensibility!)
    dynamic_kinds: dict[str, str] = {}
    for ent in known_entities:
        aff = ent.affordance
        eid = aff.entity_id
        if _contains_token(text_l, eid):
            if eid not in entity_ids:
                entity_ids.append(eid)
        dynamic_kinds[aff.kind.lower()] = aff.kind
        if aff.display_label and aff.display_label.lower() in text_l:
            if eid not in entity_ids:
                entity_ids.append(eid)

    # 2. Compound color tags first, stripping matched phrase so "紫色瓶盖" doesn't also add plain "purple"
    for cname, syns in _COLOR_TAG_SYNONYMS:
        for syn in syns:
            if _contains_token(work_l, syn):
                if cname not in color_tags:
                    color_tags.append(cname)
                work_l = re.sub(re.escape(syn.lower()), " ", work_l)
                break

    # 3. Spatial / ordering modifiers
    for sname, syns in _SPATIAL_SYNONYMS:
        for syn in syns:
            if _contains_token(text_l, syn):
                if sname not in spatial_mods:
                    spatial_mods.append(sname)
                break

    # 4. Canonical kinds
    for kname, syns in _KIND_SYNONYMS.items():
        for syn in syns:
            if _contains_token(work_l, syn):
                if kname not in kinds:
                    kinds.append(kname)
                break

    # 5. Any custom creator-defined kind present in obs
    for dk_l, dk_orig in dynamic_kinds.items():
        if dk_orig not in kinds and _contains_token(work_l, dk_l):
            kinds.append(dk_orig)

    return kinds, entity_ids, color_tags, spatial_mods


_DIRECT_OPS = frozenset(
    {
        "move_relative",
        "navigate_to_pose",
        "scan_around",
        "set_posture",
        "arm_action",
        "cargo_clamp",
        "wait",
    }
)

_DIRECT_ACTIONS = frozenset(
    {
        "MOVE_RELATIVE",
        "NAVIGATE_TO_POSE",
        "SET_POSTURE",
        "ARM_ACTION",
        "CARGO_CLAMP",
        "WAIT",
    }
)

_CHINESE_NUMERALS: dict[str, float] = {
    "半": 0.5,
    "零": 0.0,
    "一": 1.0,
    "二": 2.0,
    "两": 2.0,
    "三": 3.0,
    "四": 4.0,
    "五": 5.0,
    "六": 6.0,
    "七": 7.0,
    "八": 8.0,
    "九": 9.0,
    "十": 10.0,
}


def _parse_number_token(tok: str) -> float | None:
    s = str(tok).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    if s in _CHINESE_NUMERALS:
        return _CHINESE_NUMERALS[s]
    if s.startswith("十") and len(s) == 2 and s[1] in _CHINESE_NUMERALS:
        return 10.0 + _CHINESE_NUMERALS[s[1]]
    if s.endswith("十") and len(s) == 2 and s[0] in _CHINESE_NUMERALS:
        return _CHINESE_NUMERALS[s[0]] * 10.0
    if "十" in s and len(s) == 3 and s[0] in _CHINESE_NUMERALS and s[2] in _CHINESE_NUMERALS:
        return _CHINESE_NUMERALS[s[0]] * 10.0 + _CHINESE_NUMERALS[s[2]]
    return None


def _extract_distance_m(text: str) -> float | None:
    m = re.search(
        r"(-?\d+(?:\.\d+)?|[一二两三四五六七八九十半]{1,3})\s*(厘米|公分|cm|毫米|mm|米|meters?|m\b)",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    val = _parse_number_token(m.group(1))
    if val is None:
        return None
    unit = m.group(2).lower()
    if unit in ("厘米", "公分", "cm"):
        return val * 0.01
    if unit in ("毫米", "mm"):
        return val * 0.001
    return val


def _extract_angle_deg(text: str) -> float | None:
    m = re.search(
        r"(-?\d+(?:\.\d+)?|[一二两三四五六七八九十]{1,3})\s*(度|°|deg(?:rees?)?)",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    return _parse_number_token(m.group(1))


def _extract_duration_s(text: str) -> float | None:
    m = re.search(
        r"(\d+(?:\.\d+)?|[一二两三四五六七八九十半]{1,3})\s*(秒钟|秒|seconds?|secs?|s\b)",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    return _parse_number_token(m.group(1))


def _extract_subgoal_params(subgoal: TaskSubgoal) -> dict[str, Any]:
    """Decode ``param:<k>=<v>`` entries stored inside ``subgoal.constraints``."""
    out: dict[str, Any] = {}
    for c in subgoal.constraints:
        cs = str(c).strip()
        if not cs.startswith("param:") or "=" not in cs:
            continue
        k, raw_v = cs[len("param:") :].split("=", 1)
        k = k.strip()
        v_s = raw_v.strip()
        v_l = v_s.lower()
        if v_l in ("null", "none"):
            out[k] = None
        elif v_l == "true":
            out[k] = True
        elif v_l == "false":
            out[k] = False
        else:
            try:
                out[k] = float(v_s)
            except ValueError:
                out[k] = v_s
    return out


def _split_instruction_clauses(text: str) -> list[str]:
    """Split Chinese/English instruction into ordered semantic clauses (preserving decimals & (x, y) coords)."""
    raw = str(text).strip()
    if not raw:
        return []
    # Split on punctuation while preserving decimal points (1.5) and parenthesized coordinates (1.5, -0.5)
    parts = re.split(r"(?:[，。;；\n]+|(?<!\d)\.(?!\d)|,(?![^()]*\)))", raw)
    clauses: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # Further split sequential connectives within one sentence
        subparts = re.split(
            r"(?:然后|接着|之后|\band then\b|\bthen\b|(?=再(?:收|拿|把|捡|取|放|装|搬|站|蹲|挥|后退|前进|左转|右转|回|等|走|开|关|举|伸|打|夹)))",
            p,
            flags=re.IGNORECASE,
        )
        for sp in subparts:
            sp = sp.strip()
            if sp:
                clauses.append(sp)
    return clauses


class BilingualRuleIntentParser:
    """Compositional Chinese + English intent parser for local_rule mode."""

    def parse(
        self,
        instruction: str,
        *,
        task_epoch: int,
        known_entities: Sequence[PerceivedEntity] = (),
        prior_forbidden_kinds: Sequence[str] = (),
        prior_forbidden_ids: Sequence[str] = (),
    ) -> TaskIntentPlan:
        clauses = _split_instruction_clauses(instruction)
        subgoals: list[TaskSubgoal] = []
        forbidden_kinds: list[str] = []
        forbidden_ids: list[str] = []

        pause_requested = False
        cancel_release_requested = False
        reply_only_requested = False
        global_rough = any(
            _contains_token(instruction.lower(), m) for m in _ROUGH_TRANSPORT_MARKERS
        )

        # Quick status Q&A / physically impossible request detection (e.g., "你现在在哪？", "货仓里有什么？", "飞起来")
        instr_l = str(instruction).lower()
        if any(
            _contains_token(instr_l, q)
            for q in ("你现在在哪", "你在哪", "当前位置", "货仓里有什么", "货舱里有什么", "后备箱里有什么", "where are you", "what is in the bay", "what's in the bay", "飞起来", "起飞", "fly")
        ):
            return TaskIntentPlan(
                task_epoch=int(task_epoch),
                raw_instruction=str(instruction),
                subgoals=(),
                forbidden_kinds=(),
                forbidden_ids=(),
                on_complete="reply_only",
                decision_source="local_rule:bilingual_parser",
            )

        for clause in clauses:
            clause_l = clause.lower()
            has_neg_raw = any(_contains_token(clause_l, m) for m in _NEGATION_MARKERS)

            # A. Navigate to origin/start ("后退到起点位置", "倒车回起点", "回到起点", "回原点")
            if (not has_neg_raw) and any(
                _contains_token(clause_l, k)
                for k in ("起点", "原点", "初始位置", "return to start", "back to start", "to origin", "go home")
            ):
                is_rev = any(
                    _contains_token(clause_l, r) for r in ("后退", "倒车", "往后", "倒回", "reverse", "back up", "backward")
                )
                sg_idx = len(subgoals) + 1
                subgoals.append(
                    TaskSubgoal(
                        subgoal_id=f"sg_{sg_idx}",
                        op="navigate_to_pose",
                        target_query="start_pose",
                        target_zone="",
                        constraints=(
                            "param:target_x=0.0",
                            "param:target_y=0.0",
                            "param:target_yaw_deg=0.0",
                            f"param:reverse={'true' if is_rev else 'false'}",
                        ),
                    )
                )
                continue

            # B. Explicit world coordinates navigation ("去 (1.5, -0.5)", "navigate to 1.0, -0.5")
            coord_m = re.search(
                r"(?:去|走到|开到|移动到|导航到|navigate to|go to|move to)\s*[\(\[（]?\s*(?:x\s*=\s*)?(-?\d+(?:\.\d+)?)\s*[,，\s]+\s*(?:y\s*=\s*)?(-?\d+(?:\.\d+)?)\s*[\)\]）]?",
                clause,
                flags=re.IGNORECASE,
            )
            if (not has_neg_raw) and coord_m:
                tx = float(coord_m.group(1))
                ty = float(coord_m.group(2))
                is_rev = any(_contains_token(clause_l, r) for r in ("后退", "倒车", "reverse", "backward"))
                sg_idx = len(subgoals) + 1
                subgoals.append(
                    TaskSubgoal(
                        subgoal_id=f"sg_{sg_idx}",
                        op="navigate_to_pose",
                        target_query=f"({tx:.2f},{ty:.2f})",
                        target_zone="",
                        constraints=(
                            f"param:target_x={tx}",
                            f"param:target_y={ty}",
                            "param:target_yaw_deg=null",
                            f"param:reverse={'true' if is_rev else 'false'}",
                        ),
                    )
                )
                continue

            # C. Posture ("蹲下" / "站起来")
            if (not has_neg_raw) and any(_contains_token(clause_l, k) for k in ("蹲下", "低姿", "趴下", "crouch", "squat")):
                sg_idx = len(subgoals) + 1
                subgoals.append(
                    TaskSubgoal(
                        subgoal_id=f"sg_{sg_idx}",
                        op="set_posture",
                        target_query="crouch",
                        target_zone="",
                        constraints=("param:posture=crouch",),
                    )
                )
                continue
            if (not has_neg_raw) and any(_contains_token(clause_l, k) for k in ("站起来", "站立", "起身", "起立", "stand up", "stand")):
                sg_idx = len(subgoals) + 1
                subgoals.append(
                    TaskSubgoal(
                        subgoal_id=f"sg_{sg_idx}",
                        op="set_posture",
                        target_query="stand",
                        target_zone="",
                        constraints=("param:posture=stand",),
                    )
                )
                continue

            # D. Expressive arm & gripper actions
            if not has_neg_raw:
                arm_pose: str | None = None
                if any(_contains_token(clause_l, k) for k in ("挥挥手", "挥手", "打招呼", "wave")):
                    arm_pose = "wave"
                elif any(_contains_token(clause_l, k) for k in ("举起机械臂", "抬起机械臂", "抬起手臂", "举手", "抬手", "raise arm")):
                    arm_pose = "raise"
                elif any(_contains_token(clause_l, k) for k in ("伸出机械臂", "伸出手臂", "伸手", "extend arm")):
                    arm_pose = "extend"
                elif any(_contains_token(clause_l, k) for k in ("收起机械臂", "机械臂归位", "收回手臂", "arm home", "stow arm")):
                    arm_pose = "home"
                elif any(_contains_token(clause_l, k) for k in ("张开夹爪", "打开夹爪", "open gripper")):
                    arm_pose = "open_gripper"
                elif any(_contains_token(clause_l, k) for k in ("合上夹爪", "闭合夹爪", "关闭夹爪", "close gripper")):
                    arm_pose = "close_gripper"
                if arm_pose is not None:
                    sg_idx = len(subgoals) + 1
                    subgoals.append(
                        TaskSubgoal(
                            subgoal_id=f"sg_{sg_idx}",
                            op="arm_action",
                            target_query=arm_pose,
                            target_zone="",
                            constraints=(f"param:pose={arm_pose}",),
                        )
                    )
                    continue

            # E. Cargo bay clamp control ("打开货仓" / "夹紧货仓")
            if not has_neg_raw:
                if any(_contains_token(clause_l, k) for k in ("打开货仓", "打开货舱", "松开货仓", "松开货舱", "开货仓", "open bay", "open clamp")):
                    sg_idx = len(subgoals) + 1
                    subgoals.append(
                        TaskSubgoal(
                            subgoal_id=f"sg_{sg_idx}",
                            op="cargo_clamp",
                            target_query="open",
                            target_zone="",
                            constraints=("param:state=open",),
                        )
                    )
                    continue
                if any(_contains_token(clause_l, k) for k in ("夹紧货仓", "夹紧货舱", "锁紧货仓", "锁紧货舱", "关闭货仓", "关闭货舱", "close bay", "close clamp", "lock bay")):
                    sg_idx = len(subgoals) + 1
                    subgoals.append(
                        TaskSubgoal(
                            subgoal_id=f"sg_{sg_idx}",
                            op="cargo_clamp",
                            target_query="close",
                            target_zone="",
                            constraints=("param:state=close",),
                        )
                    )
                    continue

            # F. Scan around ("环顾四周" / "看一圈")
            if (not has_neg_raw) and any(_contains_token(clause_l, k) for k in ("环顾四周", "环顾", "看一圈", "四周看看", "扫描周围", "scan around", "look around")):
                sg_idx = len(subgoals) + 1
                subgoals.append(
                    TaskSubgoal(
                        subgoal_id=f"sg_{sg_idx}",
                        op="scan_around",
                        target_query="workshop",
                        target_zone="",
                        constraints=("param:yaw_sweep_rad=1.5",),
                    )
                )
                continue

            # G. Timed wait ("等3秒" / "wait 3 seconds") — requires explicit duration so "等我" stays pause_hold!
            if (not has_neg_raw) and any(_contains_token(clause_l, k) for k in ("等", "停", "wait")):
                dur = _extract_duration_s(clause)
                if dur is not None and dur > 0.0:
                    sg_idx = len(subgoals) + 1
                    subgoals.append(
                        TaskSubgoal(
                            subgoal_id=f"sg_{sg_idx}",
                            op="wait",
                            target_query=f"{dur:.1f}s",
                            target_zone="",
                            constraints=(f"param:duration_s={dur}",),
                        )
                    )
                    continue

            # H. Relative locomotion & turns ("后退3米", "后退", "前进1米", "左转90度", "右转", "掉头", "转一圈")
            if not has_neg_raw:
                dist_val = _extract_distance_m(clause)
                ang_val = _extract_angle_deg(clause)
                is_back = any(_contains_token(clause_l, k) for k in ("后退", "倒车", "往后退", "向后退", "退后", "back up", "move back", "go back", "reverse", "backward"))
                is_fwd = any(_contains_token(clause_l, k) for k in ("前进", "往前走", "向前走", "往前开", "向前移动", "向前", "move forward", "go forward", "forward"))
                is_left = any(_contains_token(clause_l, k) for k in ("左转", "向左转", "往左转", "turn left"))
                is_right = any(_contains_token(clause_l, k) for k in ("右转", "向右转", "往右转", "turn right"))
                is_uturn = any(_contains_token(clause_l, k) for k in ("掉头", "向后转", "转身", "turn around", "u-turn"))
                is_spin = any(_contains_token(clause_l, k) for k in ("转一圈", "转个圈", "原地转圈", "spin around"))
                if is_back or is_fwd or is_left or is_right or is_uturn or is_spin:
                    move_dist = 0.0
                    move_turn = 0.0
                    if is_back:
                        move_dist = -abs(dist_val if dist_val is not None else 0.6)
                    elif is_fwd:
                        move_dist = abs(dist_val if dist_val is not None else 0.6)
                    if is_spin:
                        move_turn = 360.0
                    elif is_uturn:
                        move_turn = 180.0
                    elif is_left:
                        move_turn = abs(ang_val if ang_val is not None else 90.0)
                    elif is_right:
                        move_turn = -abs(ang_val if ang_val is not None else 90.0)
                    sg_idx = len(subgoals) + 1
                    subgoals.append(
                        TaskSubgoal(
                            subgoal_id=f"sg_{sg_idx}",
                            op="move_relative",
                            target_query=clause.strip(),
                            target_zone="",
                            constraints=(
                                f"param:distance_m={move_dist}",
                                f"param:turn_deg={move_turn}",
                            ),
                        )
                    )
                    continue

            is_unload_clause = (not has_neg_raw) and any(
                _contains_token(clause_l, m) for m in _UNLOAD_MARKERS
            )
            if is_unload_clause:
                parts = _UNLOAD_DEST_SPLIT_RE.split(clause, maxsplit=1)
                left_raw = parts[0]
                right_raw = parts[1].strip() if len(parts) > 1 else ""

                # Strip source-bay location phrases so e.g. "蓝色货舱里" doesn't pollute source color tags
                left_clean = left_raw
                for pat in _SOURCE_BAY_STRIP_PATTERNS:
                    if pat.lower() in left_clean.lower():
                        left_clean = re.sub(re.escape(pat), " ", left_clean, flags=re.IGNORECASE)
                # Strip any remaining bay zone noun on the source side
                _, left_clean = _strip_zone_phrases(left_clean)

                src_kinds, src_ids, src_colors, src_spatial = _extract_entities_mentioned(
                    left_clean, known_entities=known_entities
                )

                dest_zone, dest_constraints = _extract_dest_surface_constraints(
                    right_raw, known_entities=known_entities
                )

                sg_idx = len(subgoals) + 1
                query_parts: list[str] = []
                constraints: list[str] = []
                for sm in src_spatial:
                    query_parts.append(sm)
                    constraints.append(sm)
                for ct in src_colors:
                    query_parts.append(ct)
                    constraints.append(f"color:{ct}")
                for eid in src_ids:
                    query_parts.append(eid)
                    constraints.append(f"entity_id:{eid}")
                for k in src_kinds:
                    query_parts.append(k)
                constraints.extend(dest_constraints)

                target_query = " ".join(query_parts).strip() or "bay_item"
                subgoals.append(
                    TaskSubgoal(
                        subgoal_id=f"sg_{sg_idx}",
                        op="unload_from_bay",
                        target_query=target_query,
                        target_zone=dest_zone,
                        constraints=tuple(constraints),
                    )
                )
                continue

            # 2-step composite pick-and-place: "把 [A] 放到/放入 [非货仓目标 B] 上"
            if (not has_neg_raw) and _UNLOAD_DEST_SPLIT_RE.search(clause):
                c_parts = _UNLOAD_DEST_SPLIT_RE.split(clause, maxsplit=1)
                c_left = c_parts[0].strip()
                c_right = c_parts[1].strip() if len(c_parts) > 1 else ""
                if c_right and not _has_bay_zone_phrase(c_right):
                    dest_zone, dest_constraints = _extract_dest_surface_constraints(
                        c_right, known_entities=known_entities
                    )
                    if dest_constraints:
                        src_kinds, src_ids, src_colors, src_spatial = _extract_entities_mentioned(
                            c_left, known_entities=known_entities
                        )
                        if src_kinds or src_ids or src_colors or src_spatial:
                            query_parts = []
                            src_constraints: list[str] = []
                            for sm in src_spatial:
                                query_parts.append(sm)
                                src_constraints.append(sm)
                            for ct in src_colors:
                                query_parts.append(ct)
                                src_constraints.append(f"color:{ct}")
                            for eid in src_ids:
                                query_parts.append(eid)
                                src_constraints.append(f"entity_id:{eid}")
                            for k in src_kinds:
                                query_parts.append(k)
                            src_query = " ".join(query_parts).strip() or c_left

                            already_in_bay = _source_entity_is_in_bay(
                                src_kinds, src_ids, src_colors, known_entities
                            )
                            if not already_in_bay:
                                sg_idx = len(subgoals) + 1
                                pick_cons = list(src_constraints)
                                if global_rough:
                                    pick_cons.append("rough_terrain_locked_transport")
                                subgoals.append(
                                    TaskSubgoal(
                                        subgoal_id=f"sg_{sg_idx}",
                                        op="pick_and_stow",
                                        target_query=src_query,
                                        target_zone="blue_bay",
                                        constraints=tuple(pick_cons),
                                    )
                                )
                            sg_idx = len(subgoals) + 1
                            subgoals.append(
                                TaskSubgoal(
                                    subgoal_id=f"sg_{sg_idx}",
                                    op="unload_from_bay",
                                    target_query=src_query,
                                    target_zone=dest_zone,
                                    constraints=tuple([*src_constraints, *dest_constraints]),
                                )
                            )
                            continue

            zone, body = _strip_zone_phrases(clause)
            body_l = body.lower()

            if any(_contains_token(body_l, m) for m in _CANCEL_RELEASE_MARKERS):
                cancel_release_requested = True
                continue

            kinds, entity_ids, color_tags, spatial_mods = _extract_entities_mentioned(
                body, known_entities=known_entities
            )

            has_neg = any(_contains_token(body_l, m) for m in _NEGATION_MARKERS)
            has_pause = any(_contains_token(body_l, m) for m in _PAUSE_MARKERS)
            has_standalone_dont_move = (
                ("别动" in body_l or "不要动" in body_l or "don't move" in body_l or "do not move" in body_l)
                and not kinds
                and not entity_ids
            )

            if has_neg and (kinds or entity_ids):
                for k in kinds:
                    if k not in forbidden_kinds:
                        forbidden_kinds.append(k)
                for eid in entity_ids:
                    if eid not in forbidden_ids:
                        forbidden_ids.append(eid)
                if has_pause:
                    pause_requested = True
                continue

            if has_pause or has_standalone_dont_move:
                pause_requested = True
                continue

            # Positive target clause: check approach-only ("走到紫色小球旁边", "靠近Bottle6g") vs pick_and_stow
            if kinds or entity_ids or color_tags or spatial_mods:
                has_approach_verb = any(
                    _contains_token(clause_l, v)
                    for v in ("走到", "开到", "靠近", "来到", "去到", "旁边", "身边", "approach", "go to", "drive to", "move to")
                )
                has_manip_verb = any(
                    _contains_token(clause_l, v)
                    for v in ("收", "拿", "抓", "捡", "取", "放", "装", "搬", "运", "pick", "grab", "stow", "put", "place", "collect", "fetch", "transport")
                )
                is_approach_only = has_approach_verb and not has_manip_verb and not _has_bay_zone_phrase(clause)

                sg_idx = len(subgoals) + 1
                query_parts: list[str] = []
                constraints: list[str] = []
                for sm in spatial_mods:
                    query_parts.append(sm)
                    constraints.append(sm)
                for ct in color_tags:
                    query_parts.append(ct)
                    constraints.append(f"color:{ct}")
                for eid in entity_ids:
                    query_parts.append(eid)
                    constraints.append(f"entity_id:{eid}")
                for k in kinds:
                    query_parts.append(k)
                clause_rough = global_rough or any(
                    _contains_token(body_l, m) for m in _ROUGH_TRANSPORT_MARKERS
                )
                if clause_rough and not is_approach_only:
                    constraints.append("rough_terrain_locked_transport")

                target_query = " ".join(query_parts).strip() or body.strip()
                subgoals.append(
                    TaskSubgoal(
                        subgoal_id=f"sg_{sg_idx}",
                        op="approach_entity" if is_approach_only else "pick_and_stow",
                        target_query=target_query,
                        target_zone="" if is_approach_only else zone,
                        constraints=tuple(constraints),
                    )
                )

        if cancel_release_requested and not subgoals:
            on_complete = "cancel_release"
        elif pause_requested and not subgoals:
            on_complete = "pause_hold"
            # Preserve prior forbidden constraints during a mid-task pause/mind-change
            for pk in prior_forbidden_kinds:
                if pk not in forbidden_kinds:
                    forbidden_kinds.append(pk)
            for pi in prior_forbidden_ids:
                if pi not in forbidden_ids:
                    forbidden_ids.append(pi)
        elif not subgoals and (forbidden_kinds or forbidden_ids):
            on_complete = "pause_hold"
        elif not subgoals and reply_only_requested:
            on_complete = "reply_only"
        elif not subgoals:
            on_complete = "unrecognized_instruction"
        else:
            on_complete = "wait_here"

        return TaskIntentPlan(
            task_epoch=int(task_epoch),
            raw_instruction=str(instruction),
            subgoals=tuple(subgoals),
            forbidden_kinds=tuple(forbidden_kinds),
            forbidden_ids=tuple(forbidden_ids),
            on_complete=on_complete,
            decision_source="local_rule:bilingual_parser",
        )


def _parse_subgoal_semantics(
    subgoal: TaskSubgoal,
    known_entities: Sequence[PerceivedEntity] = (),
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Extract ``(kinds, entity_ids, color_tags, spatial_mods)`` for the SOURCE target."""
    source_constraints = [
        c
        for c in subgoal.constraints
        if not str(c).strip().startswith(("place_on:", "param:"))
    ]
    explicit_entity_ids: list[str] = []
    explicit_spatial: list[str] = []
    for c in source_constraints:
        cs = str(c).strip()
        if cs.startswith("entity_id:"):
            eid = cs.split(":", 1)[1].strip()
            if eid and eid not in explicit_entity_ids:
                explicit_entity_ids.append(eid)
        elif cs in ("nearest", "farthest", "left", "right", "heaviest", "lightest"):
            if cs not in explicit_spatial:
                explicit_spatial.append(cs)
    # When explicit entity_id constraints pin the exact source object (e.g. VLM output
    # `target_query="place on Bin10g", constraints=("entity_id:Ball10g", "place_on:Bin10g")`),
    # trust those IDs directly so descriptive destination prose in target_query cannot conflict.
    if explicit_entity_ids:
        return [], explicit_entity_ids, [], explicit_spatial

    query_for_parse = "" if subgoal.target_query.strip().lower() == "bay_item" else subgoal.target_query
    combined = " ".join([query_for_parse, *source_constraints]).strip()
    kinds, entity_ids, color_tags, spatial_mods = _extract_entities_mentioned(
        combined, known_entities=known_entities
    )
    for c in source_constraints:
        cs = str(c).strip()
        if cs.startswith("color:"):
            tag = cs.split(":", 1)[1].strip().lower()
            if tag and tag not in color_tags:
                color_tags.append(tag)
        elif cs in ("nearest", "farthest", "left", "right", "heaviest", "lightest"):
            if cs not in spatial_mods:
                spatial_mods.append(cs)
    return kinds, entity_ids, color_tags, spatial_mods


def _entity_matches_color_tag(
    color_tags: Sequence[str],
    display_label: str,
    entity_id: str,
    required_tag: str,
) -> bool:
    req = required_tag.strip().lower()
    tags = [str(t).strip().lower() for t in color_tags]
    if req in tags:
        return True
    # Compound cap/surface tags ("purple_cap", "yellow_cap", "yellow_top") require exact tag match
    if req.endswith(("_cap", "_top")):
        return False
    if req in display_label.lower() or req in entity_id.lower():
        return True
    # Allow plain color ("purple") to match cap tag ("purple_cap"), but NEVER match surface tag ("yellow_top")
    if any(t == f"{req}_cap" for t in tags):
        return True
    return False


def _candidate_matches_color(cand: CandidateAction, required_tag: str) -> bool:
    return _entity_matches_color_tag(
        cand.metadata.get("color_tags", ()),
        cand.display_label,
        cand.entity_id,
        required_tag,
    )


def _resolve_place_target_entity(
    subgoal: TaskSubgoal,
    entities: Sequence[PerceivedEntity],
    *,
    exclude_entity_id: str | None = None,
) -> PerceivedEntity | None:
    """Resolve optional destination surface entity from ``place_on:*`` constraints."""
    place_tokens = [
        str(c).strip().split(":", 1)[1].strip()
        for c in subgoal.constraints
        if str(c).strip().startswith("place_on:") and str(c).strip().split(":", 1)[1].strip()
    ]
    if not place_tokens:
        return None

    scored: list[tuple[float, float, str, PerceivedEntity]] = []
    for ent in entities:
        if ent.in_bay_slot is not None or not ent.visible:
            continue
        aff = ent.affordance
        if exclude_entity_id and aff.entity_id == exclude_entity_id:
            continue
        total_score = 0.0
        matched_all = True
        for tok in place_tokens:
            tok_l = tok.lower()
            if aff.entity_id.lower() == tok_l:
                total_score += 20.0
            elif aff.kind.lower() == tok_l:
                total_score += 10.0
            elif _entity_matches_color_tag(aff.color_tags, aff.display_label, aff.entity_id, tok_l):
                total_score += 8.0
            else:
                matched_all = False
                break
        if matched_all:
            dist = float(ent.distance_m) if math.isfinite(ent.distance_m) else 99.0
            scored.append((-total_score, dist, aff.entity_id, ent))

    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return scored[0][3]


class LocalRuleCandidateScorer:
    """Scores and ranks ``CandidateAction`` entries against a ``TaskSubgoal``."""

    def match_and_score(
        self,
        subgoal: TaskSubgoal,
        candidates: Sequence[CandidateAction],
        *,
        known_entities: Sequence[PerceivedEntity] = (),
    ) -> tuple[list[tuple[float, CandidateAction]], list[CandidateAction]]:
        """Return ``(scored_feasible_matches, all_semantic_matches)``."""
        kinds, entity_ids, color_tags, spatial_mods = _parse_subgoal_semantics(
            subgoal, known_entities=known_entities
        )
        kinds_l = {k.lower() for k in kinds}
        eids_l = {e.lower() for e in entity_ids}

        all_semantic_matches: list[CandidateAction] = []
        scored_feasible: list[tuple[float, CandidateAction]] = []

        for cand in candidates:
            # Check semantic match against subgoal query
            if eids_l and cand.entity_id.lower() not in eids_l:
                continue
            if kinds_l and cand.entity_kind.lower() not in kinds_l:
                continue
            if color_tags and not all(_candidate_matches_color(cand, ct) for ct in color_tags):
                continue

            all_semantic_matches.append(cand)
            if not cand.feasible:
                continue

            score = 0.0
            if eids_l and cand.entity_id.lower() in eids_l:
                score += 20.0
            if kinds_l and cand.entity_kind.lower() in kinds_l:
                score += 10.0
            for ct in color_tags:
                if _candidate_matches_color(cand, ct):
                    score += 8.0
            if cand.skill == "PICK_ENTITY":
                score += 1.5

            dist = float(cand.distance_m) if math.isfinite(cand.distance_m) else 99.0
            pos_local = cand.metadata.get("pos_local_m")
            mass_kg = float(cand.metadata.get("mass_kg", 0.05) or 0.05)

            if "farthest" in spatial_mods:
                score += dist * 2.0
            elif "left" in spatial_mods and isinstance(pos_local, (list, tuple)) and len(pos_local) >= 2:
                score += float(pos_local[1]) * 3.0 - dist * 0.1
            elif "right" in spatial_mods and isinstance(pos_local, (list, tuple)) and len(pos_local) >= 2:
                score += -float(pos_local[1]) * 3.0 - dist * 0.1
            elif "heaviest" in spatial_mods:
                score += mass_kg * 20.0 - dist * 0.1
            elif "lightest" in spatial_mods:
                score += -mass_kg * 20.0 - dist * 0.1
            else:
                # Default & explicit "nearest": prefer closest feasible entity
                score += -dist * 2.0

            scored_feasible.append((score, cand))

        scored_feasible.sort(key=lambda item: (-item[0], float(item[1].distance_m), item[1].entity_id))
        return scored_feasible, all_semantic_matches


@dataclass
class _ActiveExecution:
    subgoal_id: str
    candidate_id: str | None
    entity_id: str | None
    action: str
    skill: str
    target_pos_world_m: tuple[float, float, float] | None
    bay_slot: int | None
    dispatch_sim_s: float
    slots_occupied_before: int
    subgoal_op: str = ""
    timeout_s: float | None = None


@dataclass
class _InFlightRequest:
    submitted_epoch: int
    kind: str  # "intent_parse" | "candidate_select"
    future: Future[Any]
    subgoal: TaskSubgoal | None = None
    candidates: tuple[CandidateAction, ...] = ()
    submitted_wall_ms: int = 0


class Level15Midbrain:
    """Engine-agnostic Causal Level 1.5 Midbrain (`local_rule` and `live_model`)."""

    def __init__(
        self,
        manifest: CharacterCapabilityManifest,
        *,
        mode: str = "local_rule",
        llm_client: AsyncOpenAIClient | None = None,
        ablation: str = "none",
        ablation_seed: int = 42,
        max_retries_per_subgoal: int = 1,
        target_displacement_thresh_m: float = 0.06,
        dock_timeout_s: float = 14.0,
        command_lease_ms: int = 1500,
        send_images_to_llm: bool = False,
    ) -> None:
        m = str(mode).strip().lower()
        if m not in VALID_MODES:
            raise ValueError(f"Unsupported midbrain mode {mode!r}; expected one of {sorted(VALID_MODES)}")
        ab = str(ablation).strip().lower()
        if ab not in VALID_ABLATIONS:
            raise ValueError(f"Unsupported ablation {ablation!r}; expected one of {sorted(VALID_ABLATIONS)}")

        self.manifest = manifest
        self.mode = m
        self.ablation = ab
        self._ablation_seed = int(ablation_seed)
        self.max_retries_per_subgoal = max(0, int(max_retries_per_subgoal))
        self.target_displacement_thresh_m = float(target_displacement_thresh_m)
        self.dock_timeout_s = float(dock_timeout_s)
        self.command_lease_ms = max(100, int(command_lease_ms))
        self.send_images_to_llm = bool(send_images_to_llm)

        self._llm_client: AsyncOpenAIClient | None = llm_client
        if self.mode == "live_model" and self._llm_client is None:
            self._llm_client = AsyncOpenAIClient()

        self.candidate_generator = CapabilityCandidateGenerator()
        self.rule_parser = BilingualRuleIntentParser()
        self.rule_scorer = LocalRuleCandidateScorer()

        # Epoch & execution state
        self._task_epoch: int = 0
        self._cmd_seq: int = 0
        self._plan: TaskIntentPlan | None = None
        self._subgoal_idx: int = 0
        self._active_exec: _ActiveExecution | None = None
        self._in_flight: list[_InFlightRequest] = []

        self._subgoal_retries: dict[str, int] = {}
        self._displacement_retargets: dict[str, int] = {}
        self._reobserve_attempts: dict[str, int] = {}
        self._history_tail: list[dict[str, Any]] = []

        self._paused: bool = False
        self._manual_takeover: bool = False
        self._completed: bool = False
        self._aborted: bool = False
        self._asking_player: bool = False
        self._terminal_reason: str = ""
        self._terminal_message: str = ""
        self._pending_immediate_action: tuple[str, str, str] | None = None  # (action, reason, msg)
        self._backend_error_msg: str | None = None
        self._pending_plan_reply: IntentParseReply | None = None
        self._is_recovering: bool = False

        # Telemetry & audit counters
        self.stale_replies_dropped: int = 0
        self.model_calls: int = 0
        self.rule_decisions: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self._any_measured_tokens: bool = False
        self._latencies_ms: list[float] = []
        self.decision_log: list[dict[str, Any]] = []
        self.last_candidates: list[CandidateAction] = []
        self.last_decision: MidbrainDecision | None = None

    @property
    def task_epoch(self) -> int:
        return self._task_epoch

    @property
    def plan(self) -> TaskIntentPlan | None:
        return self._plan

    def close(self) -> None:
        if self._llm_client is not None:
            self._llm_client.close()

    def reset(self) -> None:
        """Reset mission state cleanly for a new episode."""
        self._task_epoch = 0
        self._cmd_seq = 0
        self._plan = None
        self._subgoal_idx = 0
        self._active_exec = None
        self._in_flight.clear()
        self._subgoal_retries.clear()
        self._displacement_retargets.clear()
        self._reobserve_attempts.clear()
        self._history_tail.clear()
        self._paused = False
        self._manual_takeover = False
        self._completed = False
        self._aborted = False
        self._asking_player = False
        self._terminal_reason = ""
        self._terminal_message = ""
        self._pending_immediate_action = None
        self._backend_error_msg = None
        self._pending_plan_reply = None
        self._is_recovering = False
        self.stale_replies_dropped = 0
        self.model_calls = 0
        self.rule_decisions = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._any_measured_tokens = False
        self._latencies_ms.clear()
        self.decision_log.clear()
        self.last_candidates = []
        self.last_decision = None

    def _bump_epoch(self, explicit_epoch: int | None = None) -> int:
        if explicit_epoch is not None and int(explicit_epoch) >= self._task_epoch:
            self._task_epoch = int(explicit_epoch)
        else:
            self._task_epoch += 1
        return self._task_epoch

    def _summarize_visible_entities(self, obs: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        if not obs:
            return []
        out: list[dict[str, Any]] = []
        for ent in obs.get("entities", ()):
            if not isinstance(ent, PerceivedEntity):
                continue
            aff = ent.affordance
            out.append(
                {
                    "entity_id": aff.entity_id,
                    "kind": aff.kind,
                    "display_label": aff.display_label,
                    "color_tags": list(aff.color_tags),
                    "shape": _infer_entity_shape(aff.kind, aff.size_m),
                    "size_m": [round(float(v), 4) for v in aff.size_m],
                    "mass_kg": round(float(aff.mass_kg), 3),
                    "pos_world_m": (
                        [round(float(v), 3) for v in ent.pos_world_m]
                        if ent.pos_world_m is not None
                        else None
                    ),
                    "pos_local_m": (
                        [round(float(v), 3) for v in ent.pos_local_m]
                        if ent.pos_local_m is not None
                        else None
                    ),
                    "distance_m": round(float(ent.distance_m), 3) if math.isfinite(ent.distance_m) else None,
                    "visible": bool(ent.visible),
                    "in_bay_slot": ent.in_bay_slot,
                }
            )
        return out

    def _build_robot_state(self, obs: Mapping[str, Any] | None) -> dict[str, Any]:
        """Build live ``robot_state`` summary for VLM grounding and local Q&A."""
        raw_pose = obs.get("robot_pose_xy_yaw") if obs else None
        if isinstance(raw_pose, (list, tuple)) and len(raw_pose) >= 3:
            rx, ry, ryaw = float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2])
        else:
            rx, ry, ryaw = 0.0, 0.0, 0.0

        raw_start = obs.get("start_pose_xy_yaw") if obs else None
        if isinstance(raw_start, (list, tuple)) and len(raw_start) >= 3:
            sx, sy, syaw = float(raw_start[0]), float(raw_start[1]), float(raw_start[2])
        else:
            sx, sy, syaw = 0.0, 0.0, 0.0

        raw_bounds = obs.get("workshop_bounds_m") if obs else None
        if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) >= 4:
            bounds = [float(raw_bounds[i]) for i in range(4)]
        else:
            bounds = [-16.0, 16.0, -16.0, 16.0]

        entities = [e for e in (obs.get("entities", ()) if obs else ()) if isinstance(e, PerceivedEntity)]
        containment = _extract_containment(obs or {}, self.manifest.bay_slot_count)
        occupied_slots = _resolve_occupied_slots(containment, entities, self.manifest.bay_slot_count)
        items_in_bay = [
            f"{e.affordance.entity_id}({e.affordance.display_label})"
            for e in entities
            if e.in_bay_slot is not None
        ]
        return {
            "robot_pose": {
                "x_m": round(rx, 3),
                "y_m": round(ry, 3),
                "yaw_deg": round(math.degrees(ryaw), 1),
            },
            "start_pose": {
                "x_m": round(sx, 3),
                "y_m": round(sy, 3),
                "yaw_deg": round(math.degrees(syaw), 1),
            },
            "workshop_bounds_m": bounds,
            "cargo_bay": {
                "slots_total": int(self.manifest.bay_slot_count),
                "occupied_count": sum(1 for x in occupied_slots if x),
                "items_in_bay": items_in_bay,
                "clamped": containment.clamped,
                "grasped": bool(containment.grasped),
            },
        }

    def on_player_instruction(
        self,
        text: str,
        obs: Mapping[str, Any] | None = None,
        *,
        task_epoch: int | None = None,
    ) -> int:
        """Accept a new player instruction, synchronously incrementing ``task_epoch``.

        Any pending intent or in-flight LLM request from an older epoch is
        immediately superseded (and will be dropped on arrival).
        """
        prior_fk = self._plan.forbidden_kinds if self._plan is not None else ()
        prior_fi = self._plan.forbidden_ids if self._plan is not None else ()
        new_epoch = self._bump_epoch(task_epoch)

        self._active_exec = None
        self._subgoal_idx = 0
        self._subgoal_retries.clear()
        self._displacement_retargets.clear()
        self._reobserve_attempts.clear()
        self._paused = False
        self._manual_takeover = False
        self._completed = False
        self._aborted = False
        self._asking_player = False
        self._terminal_reason = ""
        self._terminal_message = ""
        self._pending_immediate_action = None
        self._backend_error_msg = None
        self._pending_plan_reply = None
        self._is_recovering = False

        self._history_tail.append(
            {"event": "player_instruction", "task_epoch": new_epoch, "text": str(text)}
        )

        robot_state = self._build_robot_state(obs)

        if self.mode == "live_model":
            self._plan = None
            if self._llm_client is None:
                self._backend_error_msg = "No AsyncOpenAIClient configured for live_model mode"
                return new_epoch
            vis_summary = self._summarize_visible_entities(obs)
            rgb_b64 = (
                encode_rgb_to_b64_jpeg(obs.get("main_rgb"))
                if (self.send_images_to_llm and obs is not None and obs.get("main_rgb") is not None)
                else None
            )
            fut = self._llm_client.submit_intent_parse(
                task_epoch=new_epoch,
                instruction=str(text),
                visible_summary=vis_summary,
                main_rgb_b64=rgb_b64,
                robot_state=robot_state,
                recent_history=self._history_tail[-14:],
            )
            self._in_flight.append(
                _InFlightRequest(
                    submitted_epoch=new_epoch,
                    kind="intent_parse",
                    future=fut,
                    submitted_wall_ms=int(time.time() * 1000),
                )
            )
            return new_epoch

        # Deterministic local_rule mode: parse synchronously (mask_instruction
        # still retains subgoal count so step() exercises masked selection cleanly)
        known_ents = tuple(
            e for e in (obs.get("entities", ()) if obs else ()) if isinstance(e, PerceivedEntity)
        )
        plan = self.rule_parser.parse(
            str(text),
            task_epoch=new_epoch,
            known_entities=known_ents,
            prior_forbidden_kinds=prior_fk,
            prior_forbidden_ids=prior_fi,
        )
        self._plan = plan
        if plan.on_complete == "pause_hold":
            self._pending_immediate_action = (
                "PAUSE_HOLD",
                "mind_change_pause",
                "收到改令/暂停指令，已取消后续抓取并保持当前姿态与夹持 / Mind-change or pause received; canceled remaining subgoals and holding grip safely.",
            )
        elif plan.on_complete == "cancel_release":
            self._pending_immediate_action = (
                "CANCEL_RELEASE",
                "player_cancel_release",
                "收到松开指令，取消任务并释放夹爪 / Release requested; canceling task and opening gripper.",
            )
        elif plan.on_complete == "reply_only":
            pose = robot_state["robot_pose"]
            bay = robot_state["cargo_bay"]
            tl = str(text).lower()
            if any(k in tl for k in ("飞", "起飞", "fly")):
                reply_txt = (
                    "Sai 001 是轮足地面机器人，无法飞行；但支持前进/后退、转向、导航、蹲站、机械臂动作及货仓取放 / "
                    "Sai 001 is a wheeled-legged ground robot and cannot fly."
                )
            else:
                bay_desc = "、".join(bay["items_in_bay"]) if bay["items_in_bay"] else "空"
                reply_txt = (
                    f"当前位置约 ({pose['x_m']:.2f} m, {pose['y_m']:.2f} m, 航向 {pose['yaw_deg']:.1f}°)，"
                    f"货仓 {bay['occupied_count']}/{bay['slots_total']} ({bay_desc}) / "
                    f"Pose=({pose['x_m']:.2f}, {pose['y_m']:.2f}, {pose['yaw_deg']:.1f}deg), bay={bay['occupied_count']}/{bay['slots_total']}."
                )
            self._pending_immediate_action = ("REPLY_ONLY", "reply_only", reply_txt)
        elif plan.on_complete == "unrecognized_instruction":
            raw_preview = str(text).strip()
            self._asking_player = True
            self._terminal_reason = "unrecognized_instruction"
            self._terminal_message = (
                f"未识别到明确的目标物件或操作（「{raw_preview}」）。请指定动作或目标，例如："
                "「后退3米」、「后退到起点位置」、「蹲下，挥挥手，再站起来」、「把黄色小球放到黄色平台上」或「停一下别动」 / "
                f"Unrecognized instruction ({raw_preview!r}). Please specify a target or skill."
            )
        return new_epoch

    def on_player_pause(
        self,
        reason: str = "player_pause",
        obs: Mapping[str, Any] | None = None,
        *,
        task_epoch: int | None = None,
    ) -> MidbrainDecision:
        """Synchronously pause & hold (preserving grip, NEVER releasing)."""
        new_epoch = self._bump_epoch(task_epoch)
        self._active_exec = None
        self._paused = True
        self._manual_takeover = False
        self._pending_immediate_action = None
        self._history_tail.append({"event": "player_pause", "task_epoch": new_epoch, "reason": reason})
        obs_mode = str(obs.get("obs_mode", "engine_assisted")) if obs else "engine_assisted"
        sim_t = float(obs.get("sim_time_s", 0.0)) if obs else 0.0
        return self._emit_decision(
            decision_source="player_control:pause_hold",
            obs_mode=obs_mode,
            action="PAUSE_HOLD",
            selected_candidate_id=None,
            skill="pause_hold",
            params={"reason": str(reason)},
            user_message="玩家暂停：保持当前位置与夹持状态，不松爪 / Player pause: holding pose and grip without dropping.",
            wall_latency_ms=0.0,
            sim_time_s=sim_t,
            count_as_rule=True,
        )

    def on_player_takeover(
        self,
        reason: str = "player_takeover",
        *,
        task_epoch: int | None = None,
    ) -> int:
        """Synchronously yield control to player manual takeover; old plan cannot resume."""
        new_epoch = self._bump_epoch(task_epoch)
        self._active_exec = None
        self._plan = None
        self._paused = False
        self._manual_takeover = True
        self._pending_immediate_action = None
        self._history_tail.append({"event": "player_takeover", "task_epoch": new_epoch, "reason": reason})
        return new_epoch

    def on_player_cancel_release(
        self,
        reason: str = "player_cancel_release",
        obs: Mapping[str, Any] | None = None,
        *,
        task_epoch: int | None = None,
    ) -> MidbrainDecision:
        """Synchronously cancel active task and explicitly open jaws."""
        new_epoch = self._bump_epoch(task_epoch)
        self._active_exec = None
        self._plan = None
        self._paused = True
        self._manual_takeover = False
        self._pending_immediate_action = None
        self._history_tail.append({"event": "player_cancel_release", "task_epoch": new_epoch, "reason": reason})
        obs_mode = str(obs.get("obs_mode", "engine_assisted")) if obs else "engine_assisted"
        sim_t = float(obs.get("sim_time_s", 0.0)) if obs else 0.0
        return self._emit_decision(
            decision_source="player_control:cancel_release",
            obs_mode=obs_mode,
            action="CANCEL_RELEASE",
            selected_candidate_id=None,
            skill="cancel_release",
            params={"reason": str(reason)},
            user_message="玩家取消任务并松开夹爪 / Player canceled task and released gripper.",
            wall_latency_ms=0.0,
            sim_time_s=sim_t,
            count_as_rule=True,
        )

    def ingest_external_reply(self, reply: IntentParseReply | CandidateSelectReply) -> bool:
        """Validate & ingest an async reply directly (strictly drops stale epochs).

        Returns ``True`` if accepted for the current ``task_epoch``, ``False`` if dropped.
        """
        if int(reply.task_epoch) != self._task_epoch:
            self.stale_replies_dropped += 1
            self.decision_log.append(
                {
                    "event": "stale_reply_dropped",
                    "reply_task_epoch": int(reply.task_epoch),
                    "current_task_epoch": self._task_epoch,
                    "model_id": getattr(reply, "model_id", "unknown"),
                    "wall_ts_ms": int(time.time() * 1000),
                }
            )
            return False
        if isinstance(reply, IntentParseReply):
            self._apply_fresh_intent_reply(reply)
            return True
        return True

    def _apply_fresh_intent_reply(self, reply: IntentParseReply) -> None:
        self.model_calls += 1
        if reply.measured_prompt_tokens is not None:
            self.total_prompt_tokens += int(reply.measured_prompt_tokens)
            self._any_measured_tokens = True
        if reply.measured_completion_tokens is not None:
            self.total_completion_tokens += int(reply.measured_completion_tokens)
            self._any_measured_tokens = True
        self._plan = reply.plan
        self._subgoal_idx = 0
        self._pending_plan_reply = reply
        self._completed = False
        self._aborted = False
        self._asking_player = False
        self._paused = False
        self._history_tail.append(
            {
                "event": "intent_parsed",
                "task_epoch": reply.task_epoch,
                "model_id": reply.model_id,
                "raw_instruction": reply.plan.raw_instruction,
                "subgoal_count": len(reply.plan.subgoals),
                "subgoals": [
                    {
                        "op": sg.op,
                        "target_query": sg.target_query,
                        "target_zone": sg.target_zone,
                        "constraints": list(sg.constraints),
                    }
                    for sg in reply.plan.subgoals
                ],
                "forbidden_kinds": list(reply.plan.forbidden_kinds),
                "on_complete": reply.plan.on_complete,
                "user_message": reply.user_message,
            }
        )
        self.decision_log.append(
            {
                "event": "intent_parsed",
                "task_epoch": reply.task_epoch,
                "decision_source": f"live_model:{reply.model_id}",
                "wall_latency_ms": float(reply.wall_latency_ms),
                "prompt_tokens": reply.measured_prompt_tokens,
                "completion_tokens": reply.measured_completion_tokens,
                "subgoal_count": len(reply.plan.subgoals),
                "forbidden_kinds": list(reply.plan.forbidden_kinds),
                "on_complete": reply.plan.on_complete,
                "user_message": reply.user_message,
                "raw_model_output": reply.raw_output,
            }
        )

    def _emit_decision(
        self,
        *,
        decision_source: str,
        obs_mode: str,
        action: str,
        selected_candidate_id: str | None,
        skill: str,
        params: dict[str, Any] | None = None,
        user_message: str = "",
        wall_latency_ms: float = 0.0,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        raw_model_output: str | None = None,
        sim_time_s: float = 0.0,
        count_as_rule: bool = False,
    ) -> MidbrainDecision:
        self._cmd_seq += 1
        now_ms = int(time.time() * 1000)
        expires_ms = now_ms + self.command_lease_ms

        src = decision_source
        if self.ablation != "none" and "+ablation:" not in src and action in ("PICK_ENTITY", "DRIVE_APPROACH", "UNLOAD_ENTITY"):
            src = f"{src}+ablation:{self.ablation}"

        dec = MidbrainDecision(
            task_epoch=self._task_epoch,
            cmd_seq=self._cmd_seq,
            decision_source=src,
            obs_mode=obs_mode,
            action=action,
            selected_candidate_id=selected_candidate_id,
            skill=skill,
            params=dict(params or {}),
            user_message=user_message,
            issued_wall_ms=now_ms,
            expires_wall_ms=expires_ms,
            wall_latency_ms=float(wall_latency_ms),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_model_output=raw_model_output,
        )
        if count_as_rule:
            self.rule_decisions += 1
        self._latencies_ms.append(float(wall_latency_ms))
        self.last_decision = dec

        # Record structured audit log entry (skip high-frequency redundant CONTINUE entries after first? Keep compact summary!)
        if action != "CONTINUE" or not self.decision_log or self.decision_log[-1].get("action") != "CONTINUE":
            self.decision_log.append(
                {
                    "event": "decision",
                    "sim_time_s": float(sim_time_s),
                    "task_epoch": dec.task_epoch,
                    "cmd_seq": dec.cmd_seq,
                    "decision_source": dec.decision_source,
                    "obs_mode": dec.obs_mode,
                    "action": dec.action,
                    "selected_candidate_id": dec.selected_candidate_id,
                    "skill": dec.skill,
                    "params": dict(dec.params),
                    "user_message": dec.user_message,
                    "wall_latency_ms": float(dec.wall_latency_ms),
                    "prompt_tokens": dec.prompt_tokens,
                    "completion_tokens": dec.completion_tokens,
                    "feasible_candidates": [c.candidate_id for c in self.last_candidates if c.feasible],
                    "rejected_candidates": [
                        {"candidate_id": c.candidate_id, "entity_id": c.entity_id, "reasons": list(c.reject_reasons)}
                        for c in self.last_candidates
                        if not c.feasible
                    ],
                }
            )
        return dec

    def _apply_ablation(
        self,
        normal_choice: CandidateAction,
        feasible_all: Sequence[CandidateAction],
    ) -> CandidateAction:
        if self.ablation == "none" or not feasible_all:
            return normal_choice
        if self.ablation == "bypass_first_candidate":
            # Raw first feasible candidate by original entity order, ignoring semantics/scoring
            ordered = sorted(
                feasible_all,
                key=lambda c: (int(c.metadata.get("raw_entity_index", 0)), c.entity_id),
            )
            return ordered[0]
        if self.ablation == "shuffle_feasible_candidates":
            pool = list(feasible_all)
            rng = random.Random(self._ablation_seed + self._task_epoch * 997 + self._cmd_seq * 31)
            rng.shuffle(pool)
            # Guarantee non-identity counterfactual permutation whenever >= 2 feasible candidates exist
            if len(pool) >= 2 and pool[0].candidate_id == normal_choice.candidate_id:
                pool = pool[1:] + pool[:1]
            return pool[0]
        if self.ablation == "mask_instruction":
            # Instruction was masked -> pick deterministically without language constraints
            return feasible_all[0]
        return normal_choice

    def _dispatch_candidate(
        self,
        *,
        cand: CandidateAction,
        subgoal: TaskSubgoal,
        obs: Mapping[str, Any],
        entities: Sequence[PerceivedEntity],
        occupied_count: int,
        decision_source: str,
        obs_mode: str,
        sim_time_s: float,
        wall_latency_ms: float,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        raw_model_output: str | None = None,
        count_as_rule: bool = False,
        user_message: str = "",
    ) -> MidbrainDecision:
        assert self._plan is not None
        forbidden_ids = list(resolve_forbidden_entity_ids(self._plan, entities))
        size_m = cand.metadata.get("size_m", [0.04, 0.04, 0.04])
        obj_width = float(cand.metadata.get("min_width_m", min(float(size_m[0]), float(size_m[1]))))
        target_xyz = list(cand.target_pos_world_m) if cand.target_pos_world_m is not None else None
        if cand.skill == "UNLOAD_ENTITY":
            action = "UNLOAD_ENTITY"
        elif cand.skill == "DRIVE_APPROACH":
            action = "DRIVE_APPROACH"
        else:
            action = "PICK_ENTITY"
        params: dict[str, Any] = {
            "entity_id": cand.entity_id,
            "target_pos_world_m": target_xyz,
            "bay_slot": cand.bay_slot,
            "forbidden_entity_ids": forbidden_ids,
            "object_width_m": obj_width,
            "subgoal_id": subgoal.subgoal_id,
        }
        place_target_ent: PerceivedEntity | None = None
        if action == "DRIVE_APPROACH":
            params["standoff_m"] = float(sum(self.manifest.dock_standoff_range_m) * 0.5)
        elif action == "UNLOAD_ENTITY":
            place_target_ent = _resolve_place_target_entity(
                subgoal, entities, exclude_entity_id=cand.entity_id
            )
            place_id = place_target_ent.affordance.entity_id if place_target_ent is not None else None
            place_pos = (
                list(place_target_ent.pos_world_m)
                if (place_target_ent is not None and place_target_ent.pos_world_m is not None)
                else None
            )
            sg_params = _extract_subgoal_params(subgoal)
            if place_target_ent is None:
                if "place_x" in sg_params and "place_y" in sg_params and sg_params["place_x"] is not None and sg_params["place_y"] is not None:
                    pz = float(sg_params.get("place_z", 0.02) or 0.02)
                    place_pos = [float(sg_params["place_x"]), float(sg_params["place_y"]), pz]
            params["place_target_entity_id"] = place_id
            params["place_pos_world_m"] = place_pos
            if ("place_offset_x" in sg_params and sg_params["place_offset_x"] is not None) or (
                "place_offset_y" in sg_params and sg_params["place_offset_y"] is not None
            ):
                ox = float(sg_params.get("place_offset_x") or 0.0)
                oy = float(sg_params.get("place_offset_y") or 0.0)
                params["place_offset_xy"] = [ox, oy]
            # Exempt explicit placement surface from forbidden-prop repulsion bubble
            if place_id is not None and place_id in params["forbidden_entity_ids"]:
                params["forbidden_entity_ids"] = [
                    fid for fid in params["forbidden_entity_ids"] if fid != place_id
                ]

        cand_dist = float(cand.distance_m) if math.isfinite(cand.distance_m) else 1.5
        if action == "UNLOAD_ENTITY":
            place_dist = 0.0
            raw_pose = obs.get("robot_pose_xy_yaw")
            p_pos = params.get("place_pos_world_m")
            if isinstance(p_pos, (list, tuple)) and len(p_pos) >= 2:
                rx = float(raw_pose[0]) if isinstance(raw_pose, (list, tuple)) and len(raw_pose) >= 2 else 0.0
                ry = float(raw_pose[1]) if isinstance(raw_pose, (list, tuple)) and len(raw_pose) >= 2 else 0.0
                place_dist = math.hypot(float(p_pos[0]) - rx, float(p_pos[1]) - ry)
            dyn_timeout_s = max(self.dock_timeout_s, 28.0, place_dist / 0.12 + 22.0)
        elif action == "DRIVE_APPROACH":
            dyn_timeout_s = max(self.dock_timeout_s, cand_dist / 0.12 + 14.0)
        else:
            dyn_timeout_s = max(self.dock_timeout_s, cand_dist / 0.12 + 12.0)

        self._active_exec = _ActiveExecution(
            subgoal_id=subgoal.subgoal_id,
            candidate_id=cand.candidate_id,
            entity_id=cand.entity_id,
            action=action,
            skill=cand.skill,
            target_pos_world_m=cand.target_pos_world_m,
            bay_slot=cand.bay_slot,
            dispatch_sim_s=sim_time_s,
            slots_occupied_before=occupied_count,
            subgoal_op=subgoal.op,
            timeout_s=dyn_timeout_s,
        )
        self._is_recovering = False
        self._history_tail.append(
            {
                "event": "dispatch",
                "subgoal_id": subgoal.subgoal_id,
                "action": action,
                "entity_id": cand.entity_id,
                "bay_slot": cand.bay_slot,
                "place_target_entity_id": params.get("place_target_entity_id"),
                "sim_time_s": round(sim_time_s, 3),
            }
        )
        if user_message:
            msg = user_message
        elif action == "UNLOAD_ENTITY":
            off_xy = params.get("place_offset_xy")
            off_str = f" (偏移 {off_xy[0]:+.3f}, {off_xy[1]:+.3f}m)" if isinstance(off_xy, list) and len(off_xy) >= 2 else ""
            if place_target_ent is not None:
                msg = (
                    f"执行 UNLOAD_ENTITY: 从货仓取出 {cand.entity_id} 放到 "
                    f"{place_target_ent.affordance.entity_id} ({place_target_ent.affordance.display_label}){off_str} / "
                    f"Unloading {cand.entity_id} onto {place_target_ent.affordance.entity_id}"
                )
            else:
                msg = (
                    f"执行 UNLOAD_ENTITY: 从货仓取出 {cand.entity_id} 放到前方地面{off_str} / "
                    f"Unloading {cand.entity_id} onto front floor"
                )
        else:
            msg = f"执行 {action}: {cand.entity_id} ({cand.display_label})"
        return self._emit_decision(
            decision_source=decision_source,
            obs_mode=obs_mode,
            action=action,
            selected_candidate_id=cand.candidate_id,
            skill=cand.skill,
            params=params,
            user_message=msg,
            wall_latency_ms=wall_latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_model_output=raw_model_output,
            sim_time_s=sim_time_s,
            count_as_rule=count_as_rule,
        )

    def _drain_in_flight(
        self,
        obs: Mapping[str, Any],
        entities: Sequence[PerceivedEntity],
        occupied_count: int,
        obs_mode: str,
        sim_time_s: float,
    ) -> MidbrainDecision | None:
        """Poll all background LLM futures non-blockingly; drop any stale epochs."""
        still_pending: list[_InFlightRequest] = []
        immediate_decision: MidbrainDecision | None = None

        for req in self._in_flight:
            if not req.future.done():
                still_pending.append(req)
                continue

            # Future completed: check epoch FIRST!
            if req.submitted_epoch != self._task_epoch:
                try:
                    _ = req.future.result()
                except Exception:
                    pass
                self.stale_replies_dropped += 1
                self.decision_log.append(
                    {
                        "event": "stale_reply_dropped",
                        "req_kind": req.kind,
                        "reply_task_epoch": req.submitted_epoch,
                        "current_task_epoch": self._task_epoch,
                        "sim_time_s": float(sim_time_s),
                        "wall_ts_ms": int(time.time() * 1000),
                    }
                )
                continue

            # Current-epoch future finished -> read result cleanly
            try:
                reply = req.future.result()
            except ModelOutputParseError as exc:
                # Output JSON parse/truncation error: server IS online! NEVER poison _backend_error_msg!
                self._active_exec = None
                self._asking_player = True
                self._terminal_reason = "model_output_parse_error"
                self._terminal_message = (
                    f"模型输出格式解析失败（服务仍在线，未断连）: {exc} / "
                    "Model output JSON parse failed (service is online, not disconnected); please re-send."
                )
                self._history_tail.append(
                    {
                        "event": "model_parse_error",
                        "task_epoch": self._task_epoch,
                        "error": str(exc)[:220],
                        "sim_time_s": round(sim_time_s, 3),
                    }
                )
                immediate_decision = self._emit_decision(
                    decision_source="live_model:parse_error",
                    obs_mode=obs_mode,
                    action="ASK_PLAYER",
                    selected_candidate_id=None,
                    skill="pause_hold",
                    params={"reason": "model_output_parse_error", "error": str(exc)},
                    user_message=self._terminal_message,
                    wall_latency_ms=float(max(0, int(time.time() * 1000) - req.submitted_wall_ms)),
                    prompt_tokens=None,
                    completion_tokens=None,
                    raw_model_output=None,
                    sim_time_s=sim_time_s,
                    count_as_rule=False,
                )
                continue
            except Exception as exc:
                self._backend_error_msg = str(exc)
                self._active_exec = None
                immediate_decision = self._emit_decision(
                    decision_source="backend_error",
                    obs_mode=obs_mode,
                    action="PAUSE_HOLD",
                    selected_candidate_id=None,
                    skill="pause_hold",
                    params={"reason": "backend_unavailable", "error": str(exc)},
                    user_message=(
                        f"模型后端不可用或已断连，已安全保持当前姿态与夹持 ({exc}) / "
                        "Model backend unavailable or disconnected; holding safely."
                    ),
                    wall_latency_ms=float(max(0, int(time.time() * 1000) - req.submitted_wall_ms)),
                    prompt_tokens=None,
                    completion_tokens=None,
                    raw_model_output=None,
                    sim_time_s=sim_time_s,
                    count_as_rule=False,
                )
                continue

            # Double-check reply's embedded task_epoch matches current_epoch
            if int(reply.task_epoch) != self._task_epoch:
                self.stale_replies_dropped += 1
                self.decision_log.append(
                    {
                        "event": "stale_reply_dropped",
                        "req_kind": req.kind,
                        "reply_task_epoch": int(reply.task_epoch),
                        "current_task_epoch": self._task_epoch,
                        "sim_time_s": float(sim_time_s),
                        "wall_ts_ms": int(time.time() * 1000),
                    }
                )
                continue

            if req.kind == "intent_parse" and isinstance(reply, IntentParseReply):
                self._apply_fresh_intent_reply(reply)
                if reply.plan.on_complete == "reply_only":
                    self._plan = None
                    self._active_exec = None
                    self._completed = False
                    self._asking_player = False
                    self._paused = False
                    self._aborted = False
                    self._pending_plan_reply = None
                    reply_msg = reply.user_message or "已收到你的消息，当前保持待命 / Message received; standing by."
                    immediate_decision = self._emit_decision(
                        decision_source=f"live_model:{reply.model_id}",
                        obs_mode=obs_mode,
                        action="REPLY_ONLY",
                        selected_candidate_id=None,
                        skill="reply_only",
                        params={"reason": "reply_only"},
                        user_message=reply_msg,
                        wall_latency_ms=reply.wall_latency_ms,
                        prompt_tokens=reply.measured_prompt_tokens,
                        completion_tokens=reply.measured_completion_tokens,
                        raw_model_output=reply.raw_output,
                        sim_time_s=sim_time_s,
                        count_as_rule=False,
                    )
                elif reply.plan.on_complete == "unrecognized_instruction":
                    self._asking_player = True
                    self._terminal_reason = "unrecognized_instruction"
                    self._terminal_message = (
                        reply.user_message
                        or f"未识别到明确的目标物件或操作（「{reply.plan.raw_instruction.strip()}」），请明确说明目标物件和动作 / "
                        f"Unrecognized instruction ({reply.plan.raw_instruction.strip()!r}); please clarify target and action."
                    )
                    self._active_exec = None
                    immediate_decision = self._emit_decision(
                        decision_source=f"live_model:{reply.model_id}",
                        obs_mode=obs_mode,
                        action="ASK_PLAYER",
                        selected_candidate_id=None,
                        skill="pause_hold",
                        params={"reason": "unrecognized_instruction"},
                        user_message=self._terminal_message,
                        wall_latency_ms=reply.wall_latency_ms,
                        prompt_tokens=reply.measured_prompt_tokens,
                        completion_tokens=reply.measured_completion_tokens,
                        raw_model_output=reply.raw_output,
                        sim_time_s=sim_time_s,
                        count_as_rule=False,
                    )
                elif reply.plan.on_complete == "pause_hold" or (
                    len(reply.plan.subgoals) == 0 and reply.plan.on_complete != "cancel_release"
                ):
                    self._paused = True
                    self._active_exec = None
                    immediate_decision = self._emit_decision(
                        decision_source=f"live_model:{reply.model_id}",
                        obs_mode=obs_mode,
                        action="PAUSE_HOLD",
                        selected_candidate_id=None,
                        skill="pause_hold",
                        params={"reason": "mind_change_pause"},
                        user_message="收到改令/暂停指令，已保持当前姿态与夹持 / Mind-change or pause received; holding pose and grip.",
                        wall_latency_ms=reply.wall_latency_ms,
                        prompt_tokens=reply.measured_prompt_tokens,
                        completion_tokens=reply.measured_completion_tokens,
                        raw_model_output=reply.raw_output,
                        sim_time_s=sim_time_s,
                        count_as_rule=False,
                    )
                elif reply.plan.on_complete == "cancel_release":
                    self._paused = True
                    self._active_exec = None
                    immediate_decision = self._emit_decision(
                        decision_source=f"live_model:{reply.model_id}",
                        obs_mode=obs_mode,
                        action="CANCEL_RELEASE",
                        selected_candidate_id=None,
                        skill="cancel_release",
                        params={"reason": "player_cancel_release"},
                        user_message="收到取消并松爪指令 / Cancel and release requested.",
                        wall_latency_ms=reply.wall_latency_ms,
                        prompt_tokens=reply.measured_prompt_tokens,
                        completion_tokens=reply.measured_completion_tokens,
                        raw_model_output=reply.raw_output,
                        sim_time_s=sim_time_s,
                        count_as_rule=False,
                    )

            elif req.kind == "candidate_select" and isinstance(reply, CandidateSelectReply):
                self.model_calls += 1
                if reply.measured_prompt_tokens is not None:
                    self.total_prompt_tokens += int(reply.measured_prompt_tokens)
                    self._any_measured_tokens = True
                if reply.measured_completion_tokens is not None:
                    self.total_completion_tokens += int(reply.measured_completion_tokens)
                    self._any_measured_tokens = True
                immediate_decision = self._resolve_model_candidate_reply(
                    reply=reply,
                    subgoal=req.subgoal,
                    obs=obs,
                    entities=entities,
                    occupied_count=occupied_count,
                    obs_mode=obs_mode,
                    sim_time_s=sim_time_s,
                )

        self._in_flight = still_pending
        return immediate_decision

    def _resolve_model_candidate_reply(
        self,
        *,
        reply: CandidateSelectReply,
        subgoal: TaskSubgoal | None,
        obs: Mapping[str, Any],
        entities: Sequence[PerceivedEntity],
        occupied_count: int,
        obs_mode: str,
        sim_time_s: float,
    ) -> MidbrainDecision:
        """Re-verify model's chosen candidate against current physical feasibility before executing."""
        src = f"live_model:{reply.model_id}"
        if self._plan is None or subgoal is None:
            return self._emit_decision(
                decision_source=src,
                obs_mode=obs_mode,
                action="PAUSE_HOLD",
                selected_candidate_id=None,
                skill="pause_hold",
                params={"reason": "no_active_subgoal"},
                user_message=reply.user_message or reply.reason,
                wall_latency_ms=reply.wall_latency_ms,
                prompt_tokens=reply.measured_prompt_tokens,
                completion_tokens=reply.measured_completion_tokens,
                raw_model_output=reply.raw_output,
                sim_time_s=sim_time_s,
            )

        # Re-run capability filter right now against fresh obs before committing!
        fresh_candidates = self.candidate_generator.generate(
            self._plan, obs, self.manifest, subgoal=subgoal
        )
        self.last_candidates = fresh_candidates
        feasible_map = {c.candidate_id: c for c in fresh_candidates if c.feasible}
        feasible_list = [c for c in fresh_candidates if c.feasible]

        if reply.action in ("ABORT_EXPLAIN", "ASK_PLAYER", "PAUSE_HOLD", "REOBSERVE_SCAN"):
            if reply.action == "ABORT_EXPLAIN":
                self._aborted = True
                self._terminal_reason = reply.reason or "model_abort"
                self._terminal_message = reply.user_message or reply.reason
            elif reply.action == "ASK_PLAYER":
                self._asking_player = True
                self._terminal_reason = reply.reason or "model_clarify"
                self._terminal_message = reply.user_message or reply.reason
            elif reply.action == "PAUSE_HOLD":
                self._paused = True
            return self._emit_decision(
                decision_source=src,
                obs_mode=obs_mode,
                action=reply.action,
                selected_candidate_id=None,
                skill=reply.action.lower(),
                params={"reason": reply.reason, "subgoal_id": subgoal.subgoal_id},
                user_message=reply.user_message or reply.reason,
                wall_latency_ms=reply.wall_latency_ms,
                prompt_tokens=reply.measured_prompt_tokens,
                completion_tokens=reply.measured_completion_tokens,
                raw_model_output=reply.raw_output,
                sim_time_s=sim_time_s,
            )

        chosen = feasible_map.get(reply.selected_candidate_id or "")
        if chosen is None:
            # Model proposed an infeasible or nonexistent candidate -> reject safely!
            self._aborted = True
            self._terminal_reason = "model_selected_infeasible_candidate"
            self._terminal_message = (
                f"模型选择了当前不可行候选 ({reply.selected_candidate_id})，已由中脑物理核验拦截并安全停机 / "
                f"Model proposed infeasible candidate {reply.selected_candidate_id!r}; rejected by physical pre-check."
            )
            return self._emit_decision(
                decision_source=src,
                obs_mode=obs_mode,
                action="ABORT_EXPLAIN",
                selected_candidate_id=None,
                skill="pause_hold",
                params={
                    "reason": self._terminal_reason,
                    "proposed_candidate_id": reply.selected_candidate_id,
                },
                user_message=self._terminal_message,
                wall_latency_ms=reply.wall_latency_ms,
                prompt_tokens=reply.measured_prompt_tokens,
                completion_tokens=reply.measured_completion_tokens,
                raw_model_output=reply.raw_output,
                sim_time_s=sim_time_s,
            )

        # Apply causal ablation if configured
        final_cand = self._apply_ablation(chosen, feasible_list)
        return self._dispatch_candidate(
            cand=final_cand,
            subgoal=subgoal,
            obs=obs,
            entities=entities,
            occupied_count=occupied_count,
            decision_source=src,
            obs_mode=obs_mode,
            sim_time_s=sim_time_s,
            wall_latency_ms=reply.wall_latency_ms,
            prompt_tokens=reply.measured_prompt_tokens,
            completion_tokens=reply.measured_completion_tokens,
            raw_model_output=reply.raw_output,
            user_message=reply.user_message or reply.reason,
        )

    def _has_current_epoch_in_flight(self) -> bool:
        return any(req.submitted_epoch == self._task_epoch for req in self._in_flight)

    def _diagnose_no_feasible_match(
        self,
        *,
        subgoal: TaskSubgoal,
        all_candidates: Sequence[CandidateAction],
        semantic_matches: Sequence[CandidateAction],
        obs_mode: str,
        sim_time_s: float,
        t0: float,
    ) -> MidbrainDecision | None:
        """Handle when no feasible candidate satisfies ``subgoal``.

        Returns ``None`` if the subgoal is already physically satisfied (caller
        advances to next subgoal), else returns an honest ``MidbrainDecision``.
        """
        sg_id = subgoal.subgoal_id
        all_reasons: set[str] = set()
        for c in semantic_matches:
            all_reasons.update(c.reject_reasons)

        # 0. Unload-from-bay subgoal: NEVER treat NOT_IN_BAY as already satisfied!
        if str(subgoal.op).strip().lower() in _UNLOAD_OPS:
            all_cand_reasons = {r for c in all_candidates for r in c.reject_reasons}
            if REJECT_NO_UNLOAD_SKILL in all_reasons or REJECT_NO_UNLOAD_SKILL in all_cand_reasons:
                self._aborted = True
                self._terminal_reason = "no_unload_skill"
                self._terminal_message = (
                    f"当前角色能力清单不支持从货仓取出 ({subgoal.target_query}) / "
                    f"Active character capability manifest does not support UNLOAD_ENTITY for {subgoal.target_query!r}."
                )
                return self._emit_decision(
                    decision_source="local_rule:capability_refusal",
                    obs_mode=obs_mode,
                    action="ABORT_EXPLAIN",
                    selected_candidate_id=None,
                    skill="pause_hold",
                    params={"reason": "no_unload_skill", "subgoal_id": sg_id},
                    user_message=self._terminal_message,
                    wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    sim_time_s=sim_time_s,
                    count_as_rule=True,
                )
            if REJECT_FORBIDDEN_BY_INTENT in all_reasons and REJECT_NOT_IN_BAY not in all_reasons:
                self._aborted = True
                self._terminal_reason = "forbidden_by_intent"
                self._terminal_message = (
                    f"目标「{subgoal.target_query}」与当前禁止触碰约束冲突，无法取出 / "
                    f"Target {subgoal.target_query!r} conflicts with forbidden-entity constraint."
                )
                return self._emit_decision(
                    decision_source="local_rule:capability_refusal",
                    obs_mode=obs_mode,
                    action="ABORT_EXPLAIN",
                    selected_candidate_id=None,
                    skill="pause_hold",
                    params={"reason": "forbidden_by_intent", "subgoal_id": sg_id},
                    user_message=self._terminal_message,
                    wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    sim_time_s=sim_time_s,
                    count_as_rule=True,
                )
            self._aborted = True
            self._terminal_reason = "not_in_bay"
            self._terminal_message = (
                f"货仓里没有找到匹配的可取出物品「{subgoal.target_query}」，无法执行取出 / "
                f"No matching item ({subgoal.target_query!r}) found in cargo bay to unload."
            )
            return self._emit_decision(
                decision_source="local_rule:capability_refusal",
                obs_mode=obs_mode,
                action="ABORT_EXPLAIN",
                selected_candidate_id=None,
                skill="pause_hold",
                params={"reason": "not_in_bay", "subgoal_id": sg_id},
                user_message=self._terminal_message,
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        # 1. All matching entities are ALREADY in the bay -> subgoal already satisfied!
        if semantic_matches and all(REJECT_ALREADY_IN_BAY in c.reject_reasons for c in semantic_matches):
            return None

        # 2. Cargo bay full (either on semantic matches or across all non-bay entities)
        non_bay_reasons = {r for c in all_candidates if REJECT_ALREADY_IN_BAY not in c.reject_reasons for r in c.reject_reasons}
        if REJECT_BAY_FULL in all_reasons or (not semantic_matches and REJECT_BAY_FULL in non_bay_reasons):
            self._aborted = True
            self._terminal_reason = "bay_full"
            self._terminal_message = (
                f"货仓已满 ({self.manifest.bay_slot_count}/{self.manifest.bay_slot_count})，无法继续装入「{subgoal.target_query}」 / "
                f"Cargo bay is full ({self.manifest.bay_slot_count}/{self.manifest.bay_slot_count}); cannot stow {subgoal.target_query!r}."
            )
            return self._emit_decision(
                decision_source="local_rule:capability_refusal",
                obs_mode=obs_mode,
                action="ABORT_EXPLAIN",
                selected_candidate_id=None,
                skill="pause_hold",
                params={"reason": "bay_full", "subgoal_id": sg_id},
                user_message=self._terminal_message,
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        # 3. Unclampable below 30 mm for rough-terrain locked transport
        if REJECT_UNCLAMPABLE_BELOW_30MM in all_reasons:
            min_gap_mm = int(round(self.manifest.min_clamped_width_m * 1000.0))
            self._aborted = True
            self._terminal_reason = "unclampable_below_30mm"
            self._terminal_message = (
                f"目标「{subgoal.target_query}」宽度小于 Sai 001 货仓最小夹紧间隙 {min_gap_mm} mm "
                f"({int(round(self.manifest.bay_open_gap_m * 1000))} - 2×{int(round(self.manifest.bay_slider_stroke_m * 1000))} mm)，"
                f"无法在崎岖地形下安全锁紧运输，已拒绝执行 / Target width is below Sai 001's {min_gap_mm} mm minimum clamp gap; "
                "refusing unsafe rough-terrain locked transport."
            )
            return self._emit_decision(
                decision_source="local_rule:capability_refusal",
                obs_mode=obs_mode,
                action="ABORT_EXPLAIN",
                selected_candidate_id=None,
                skill="pause_hold",
                params={"reason": "unclampable_below_30mm", "subgoal_id": sg_id, "min_clamped_width_m": self.manifest.min_clamped_width_m},
                user_message=self._terminal_message,
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        # 4. Forbidden by intent
        if REJECT_FORBIDDEN_BY_INTENT in all_reasons and REJECT_NOT_VISIBLE_OCCLUDED not in all_reasons:
            self._aborted = True
            self._terminal_reason = "forbidden_by_intent"
            self._terminal_message = (
                f"目标「{subgoal.target_query}」与当前禁止触碰约束冲突，已停止执行 / "
                f"Target {subgoal.target_query!r} conflicts with forbidden-entity intent constraint."
            )
            return self._emit_decision(
                decision_source="local_rule:capability_refusal",
                obs_mode=obs_mode,
                action="ABORT_EXPLAIN",
                selected_candidate_id=None,
                skill="pause_hold",
                params={"reason": "forbidden_by_intent", "subgoal_id": sg_id},
                user_message=self._terminal_message,
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        # 5. Occluded, pose unknown, or missing -> scan once before asking player
        scans = self._reobserve_attempts.get(sg_id, 0)
        if scans < 1:
            self._reobserve_attempts[sg_id] = scans + 1
            self._active_exec = _ActiveExecution(
                subgoal_id=sg_id,
                candidate_id=None,
                entity_id=None,
                action="REOBSERVE_SCAN",
                skill="REOBSERVE_SCAN",
                target_pos_world_m=None,
                bay_slot=None,
                dispatch_sim_s=sim_time_s,
                slots_occupied_before=0,
            )
            return self._emit_decision(
                decision_source="local_rule:seer_reobserve",
                obs_mode=obs_mode,
                action="REOBSERVE_SCAN",
                selected_candidate_id=None,
                skill="REOBSERVE_SCAN",
                params={"reason": "target_occluded_or_missing", "subgoal_id": sg_id, "yaw_sweep_rad": 0.9},
                user_message=f"未看到可行目标「{subgoal.target_query}」，正在环顾重新确认 / Target not visible; scanning to re-locate.",
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        reason = (
            "target_occluded"
            if (REJECT_NOT_VISIBLE_OCCLUDED in all_reasons or REJECT_POSE_UNKNOWN in all_reasons)
            else "target_not_found"
        )
        self._asking_player = True
        self._terminal_reason = reason
        self._terminal_message = (
            f"重新扫描后仍找不到可抓取的目标「{subgoal.target_query}」（可能被遮挡或已移出视野），请确认目标位置 / "
            f"Could not locate a feasible target for {subgoal.target_query!r} after scanning (occluded or missing); please clarify."
        )
        return self._emit_decision(
            decision_source="local_rule:clarify_missing",
            obs_mode=obs_mode,
            action="ASK_PLAYER",
            selected_candidate_id=None,
            skill="pause_hold",
            params={"reason": reason, "subgoal_id": sg_id},
            user_message=self._terminal_message,
            wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
            sim_time_s=sim_time_s,
            count_as_rule=True,
        )

    def step(self, obs: Mapping[str, Any]) -> MidbrainDecision:
        """Advance Level 1.5 Midbrain by one non-blocking tick and emit a ``MidbrainDecision``."""
        t0 = time.perf_counter()
        obs_mode = str(obs.get("obs_mode", "engine_assisted"))
        sim_time_s = float(obs.get("sim_time_s", 0.0) or 0.0)
        goal_status = str(obs.get("goal_status", "IDLE")).strip().upper()
        manip_phase = str(obs.get("manip_phase", "IDLE")).strip().upper()
        hold_reason = str(obs.get("hold_reason", "") or "").strip()
        goal_elapsed_s = float(obs.get("goal_elapsed_s", 0.0) or 0.0)
        path_blocked = bool(obs.get("path_blocked", False))

        entities: list[PerceivedEntity] = [
            e for e in obs.get("entities", ()) if isinstance(e, PerceivedEntity)
        ]
        entity_by_id = {e.affordance.entity_id: e for e in entities}
        containment = _extract_containment(obs, self.manifest.bay_slot_count)
        occupied_slots = _resolve_occupied_slots(containment, entities, self.manifest.bay_slot_count)
        occupied_count = sum(1 for x in occupied_slots if x)

        # 0. Sync externally bumped epoch (e.g., player takeover directly on env)
        obs_epoch = obs.get("task_epoch")
        if obs_epoch is not None and int(obs_epoch) > self._task_epoch:
            self._task_epoch = int(obs_epoch)
            self._active_exec = None
            self._plan = None
            self._paused = True

        # 1. Drain completed async LLM futures non-blockingly (drops stale epochs!)
        async_dec = self._drain_in_flight(obs, entities, occupied_count, obs_mode, sim_time_s)
        if async_dec is not None:
            return async_dec

        # 2. If an LLM request for the CURRENT epoch is still in flight -> never block physics!
        if self._has_current_epoch_in_flight():
            if goal_status == "ACTIVE" or containment.grasped:
                return self._emit_decision(
                    decision_source="local_rule:awaiting_model",
                    obs_mode=obs_mode,
                    action="PAUSE_HOLD",
                    selected_candidate_id=None,
                    skill="pause_hold",
                    params={"reason": "awaiting_model_reply"},
                    user_message="等待模型解析新指令，先安全保持当前姿态与夹持 / Awaiting async model reply; holding pose and grip.",
                    wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    sim_time_s=sim_time_s,
                    count_as_rule=True,
                )
            return self._emit_decision(
                decision_source="local_rule:awaiting_model",
                obs_mode=obs_mode,
                action="CONTINUE",
                selected_candidate_id=None,
                skill="idle",
                params={"reason": "awaiting_model_reply"},
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        # 3. Backend error / manual takeover / explicit immediate action / paused / terminal states
        if self._backend_error_msg is not None:
            return self._emit_decision(
                decision_source="backend_error",
                obs_mode=obs_mode,
                action="PAUSE_HOLD",
                selected_candidate_id=None,
                skill="pause_hold",
                params={"reason": "backend_unavailable", "error": self._backend_error_msg},
                user_message="模型服务不可用，继续安全保持 / Model backend unavailable; holding safely.",
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                prompt_tokens=None,
                completion_tokens=None,
                sim_time_s=sim_time_s,
                count_as_rule=False,
            )

        if self._manual_takeover:
            return self._emit_decision(
                decision_source="local_rule:player_takeover",
                obs_mode=obs_mode,
                action="CONTINUE",
                selected_candidate_id=None,
                skill="player_drive",
                params={"reason": "player_takeover"},
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        if self._pending_immediate_action is not None:
            imm_action, imm_reason, imm_msg = self._pending_immediate_action
            self._pending_immediate_action = None
            self._active_exec = None
            if imm_action == "REPLY_ONLY":
                self._plan = None
                self._paused = False
                self._completed = False
                self._asking_player = False
                self._aborted = False
            else:
                self._paused = True
            return self._emit_decision(
                decision_source=f"local_rule:{imm_reason}",
                obs_mode=obs_mode,
                action=imm_action,
                selected_candidate_id=None,
                skill=imm_action.lower(),
                params={"reason": imm_reason},
                user_message=imm_msg,
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        if self._paused:
            if goal_status == "ACTIVE":
                return self._emit_decision(
                    decision_source="local_rule:paused_hold",
                    obs_mode=obs_mode,
                    action="PAUSE_HOLD",
                    selected_candidate_id=None,
                    skill="pause_hold",
                    params={"reason": "paused_waiting_for_player"},
                    user_message="已暂停并保持当前姿态与夹持 / Paused; holding pose and grip.",
                    wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    sim_time_s=sim_time_s,
                    count_as_rule=True,
                )
            return self._emit_decision(
                decision_source="local_rule:paused_hold",
                obs_mode=obs_mode,
                action="CONTINUE",
                selected_candidate_id=None,
                skill="pause_hold",
                params={"reason": "paused_waiting_for_player"},
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        if self._completed:
            return self._emit_decision(
                decision_source="local_rule:plan_complete",
                obs_mode=obs_mode,
                action="COMPLETE",
                selected_candidate_id=None,
                skill="idle",
                params={"reason": "all_subgoals_completed"},
                user_message=self._terminal_message or "全部子目标已完成，原地等待 / All subgoals completed.",
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        if self._aborted:
            return self._emit_decision(
                decision_source="local_rule:aborted_hold",
                obs_mode=obs_mode,
                action="ABORT_EXPLAIN",
                selected_candidate_id=None,
                skill="pause_hold",
                params={"reason": self._terminal_reason},
                user_message=self._terminal_message,
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        if self._asking_player:
            if self._terminal_reason == "unrecognized_instruction":
                ask_src = "local_rule:unrecognized_instruction"
            elif self._terminal_reason == "model_output_parse_error":
                ask_src = "live_model:parse_error"
            else:
                ask_src = "local_rule:ask_player_hold"
            return self._emit_decision(
                decision_source=ask_src,
                obs_mode=obs_mode,
                action="ASK_PLAYER",
                selected_candidate_id=None,
                skill="pause_hold",
                params={"reason": self._terminal_reason},
                user_message=self._terminal_message,
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        if self._plan is None:
            return self._emit_decision(
                decision_source="local_rule:idle",
                obs_mode=obs_mode,
                action="CONTINUE",
                selected_candidate_id=None,
                skill="idle",
                params={"reason": "no_plan"},
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        # 4. Monitor active execution via SEER state predicates
        if self._active_exec is not None:
            mon_dec = self._monitor_active_execution(
                obs=obs,
                entities=entities,
                entity_by_id=entity_by_id,
                containment=containment,
                occupied_count=occupied_count,
                goal_status=goal_status,
                manip_phase=manip_phase,
                hold_reason=hold_reason,
                goal_elapsed_s=goal_elapsed_s,
                path_blocked=path_blocked,
                obs_mode=obs_mode,
                sim_time_s=sim_time_s,
                t0=t0,
            )
            if mon_dec is not None:
                return mon_dec
            # If monitor cleared _active_exec (e.g. target displaced, approach done, retry),
            # fall through immediately to Step 5 to select & dispatch the next action!

        # 5. Select & dispatch candidate for current subgoal
        return self._select_and_dispatch_current_subgoal(
            obs=obs,
            entities=entities,
            containment=containment,
            occupied_count=occupied_count,
            goal_status=goal_status,
            obs_mode=obs_mode,
            sim_time_s=sim_time_s,
            t0=t0,
        )

    def _monitor_active_execution(
        self,
        *,
        obs: Mapping[str, Any],
        entities: Sequence[PerceivedEntity],
        entity_by_id: Mapping[str, PerceivedEntity],
        containment: ContainmentState,
        occupied_count: int,
        goal_status: str,
        manip_phase: str,
        hold_reason: str,
        goal_elapsed_s: float,
        path_blocked: bool,
        obs_mode: str,
        sim_time_s: float,
        t0: float,
    ) -> MidbrainDecision | None:
        exec_state = self._active_exec
        assert exec_state is not None
        sg_id = exec_state.subgoal_id

        # Case A: Goal currently ACTIVE -> run SEER predicates
        if goal_status == "ACTIVE":
            # Predicate 1: Path blocked
            if path_blocked or "blocked" in hold_reason.lower() or "obstacle" in hold_reason.lower():
                self._active_exec = None
                return self._handle_failure_with_bounded_retry(
                    sg_id=sg_id,
                    failure_reason="path_blocked",
                    explanation_zh_en="前方通路被障碍物阻挡，重试后仍无法安全绕行，已安全停机 / Path blocked by obstacle; stopped safely after bounded retry.",
                    obs_mode=obs_mode,
                    sim_time_s=sim_time_s,
                    t0=t0,
                    allow_retry=True,
                )

            # Predicate 2: Dynamic execution timeout so multi-meter drives & unloads never false-timeout
            elapsed = max(goal_elapsed_s, max(0.0, sim_time_s - exec_state.dispatch_sim_s))
            if exec_state.timeout_s is not None:
                effective_timeout_s = float(exec_state.timeout_s)
            elif exec_state.action == "UNLOAD_ENTITY":
                effective_timeout_s = max(self.dock_timeout_s, 28.0)
            else:
                effective_timeout_s = self.dock_timeout_s
            if elapsed > effective_timeout_s:
                self._active_exec = None
                return self._handle_failure_with_bounded_retry(
                    sg_id=sg_id,
                    failure_reason="dock_timeout",
                    explanation_zh_en="动作执行超时，重试后仍未成功，已安全停机 / Action timed out; stopped safely after bounded retry.",
                    obs_mode=obs_mode,
                    sim_time_s=sim_time_s,
                    t0=t0,
                    allow_retry=True,
                )

            # Predicate 3: Target displaced mid-approach (> 0.06 m) or became occluded
            in_hand = containment.grasped or (manip_phase in _IN_HAND_MANIP_PHASES)
            if (
                exec_state.action not in ("UNLOAD_ENTITY", "REOBSERVE_SCAN", *_DIRECT_ACTIONS)
                and exec_state.entity_id is not None
                and not in_hand
            ):
                ent = entity_by_id.get(exec_state.entity_id)
                if ent is not None and ent.in_bay_slot is None:
                    if not ent.visible:
                        self._active_exec = None
                        self._is_recovering = True
                        self._history_tail.append(
                            {
                                "event": "seer_target_occluded",
                                "entity_id": exec_state.entity_id,
                                "sim_time_s": round(sim_time_s, 3),
                            }
                        )
                        return None  # Fall through to Step 5 (re-filter / scan)
                    if ent.pos_world_m is not None and exec_state.target_pos_world_m is not None:
                        disp = math.hypot(
                            float(ent.pos_world_m[0]) - float(exec_state.target_pos_world_m[0]),
                            float(ent.pos_world_m[1]) - float(exec_state.target_pos_world_m[1]),
                        )
                        if disp > self.target_displacement_thresh_m:
                            retargets = self._displacement_retargets.get(sg_id, 0)
                            self._active_exec = None
                            self._history_tail.append(
                                {
                                    "event": "seer_target_displaced",
                                    "entity_id": exec_state.entity_id,
                                    "displacement_m": round(disp, 4),
                                    "sim_time_s": round(sim_time_s, 3),
                                }
                            )
                            if retargets < 3:
                                self._displacement_retargets[sg_id] = retargets + 1
                                self._is_recovering = True
                                return None  # Fall through immediately to re-approach/re-pick!
                            self._aborted = True
                            self._terminal_reason = "target_moving_continuously"
                            self._terminal_message = (
                                "目标连续发生位移，超过重追踪上限，已安全停机 / "
                                "Target kept shifting beyond retarget limit; stopped safely."
                            )
                            return self._emit_decision(
                                decision_source="local_rule:seer_abort",
                                obs_mode=obs_mode,
                                action="ABORT_EXPLAIN",
                                selected_candidate_id=None,
                                skill="pause_hold",
                                params={"reason": self._terminal_reason, "displacement_m": disp},
                                user_message=self._terminal_message,
                                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                                sim_time_s=sim_time_s,
                                count_as_rule=True,
                            )

            # Nominal active progress -> 0 LLM tokens!
            return self._emit_decision(
                decision_source="local_rule:seer_nominal",
                obs_mode=obs_mode,
                action="CONTINUE",
                selected_candidate_id=exec_state.candidate_id,
                skill=exec_state.skill,
                params={"entity_id": exec_state.entity_id, "subgoal_id": sg_id},
                wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                sim_time_s=sim_time_s,
                count_as_rule=True,
            )

        # Case B: Goal SUCCEEDED (or returned to IDLE after execution time)
        active_tid = obs.get("active_target_id")
        stale_other_target = (
            active_tid is not None
            and exec_state.entity_id is not None
            and str(active_tid) != str(exec_state.entity_id)
        )
        if not stale_other_target and (
            goal_status == "SUCCEEDED"
            or (goal_status == "IDLE" and (sim_time_s - exec_state.dispatch_sim_s) > 0.20)
        ):
            self._active_exec = None
            if exec_state.action in _DIRECT_ACTIONS or (
                exec_state.action == "DRIVE_APPROACH"
                and exec_state.subgoal_op.strip().lower() in _APPROACH_OPS
            ) or (
                exec_state.action == "REOBSERVE_SCAN"
                and exec_state.subgoal_op.strip().lower() == "scan_around"
            ):
                self._history_tail.append(
                    {
                        "event": "subgoal_completed",
                        "subgoal_id": sg_id,
                        "action": exec_state.action,
                        "entity_id": exec_state.entity_id,
                        "sim_time_s": round(sim_time_s, 3),
                    }
                )
                self._subgoal_idx += 1
                assert self._plan is not None
                if self._subgoal_idx >= len(self._plan.subgoals):
                    self._completed = True
                    self._terminal_message = "任务全部完成，已原地等待 / All subgoals completed; waiting here."
                    self._history_tail.append(
                        {"event": "plan_complete", "task_epoch": self._task_epoch, "sim_time_s": round(sim_time_s, 3)}
                    )
                    return self._emit_decision(
                        decision_source="local_rule:plan_complete",
                        obs_mode=obs_mode,
                        action="COMPLETE",
                        selected_candidate_id=None,
                        skill="idle",
                        params={"reason": "all_subgoals_completed"},
                        user_message=self._terminal_message,
                        wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        sim_time_s=sim_time_s,
                        count_as_rule=True,
                    )
                return None  # Chain immediately into next subgoal!

            if exec_state.action in ("DRIVE_APPROACH", "REOBSERVE_SCAN"):
                self._history_tail.append(
                    {"event": f"{exec_state.action.lower()}_done", "subgoal_id": sg_id}
                )
                return None  # Proceed to PICK_ENTITY or re-evaluate subgoal

            if exec_state.action == "PICK_ENTITY":
                # Verify physical bay containment honestly!
                ent = entity_by_id.get(exec_state.entity_id or "")
                in_bay_confirmed = (
                    (ent is not None and ent.in_bay_slot is not None)
                    or (occupied_count > exec_state.slots_occupied_before)
                )
                if in_bay_confirmed:
                    self._history_tail.append(
                        {
                            "event": "subgoal_completed",
                            "subgoal_id": sg_id,
                            "entity_id": exec_state.entity_id,
                            "sim_time_s": round(sim_time_s, 3),
                        }
                    )
                    self._subgoal_idx += 1
                    assert self._plan is not None
                    if self._subgoal_idx >= len(self._plan.subgoals):
                        self._completed = True
                        self._terminal_message = "任务全部完成，已原地等待 / All subgoals completed; waiting here."
                        self._history_tail.append(
                            {"event": "plan_complete", "task_epoch": self._task_epoch, "sim_time_s": round(sim_time_s, 3)}
                        )
                        return self._emit_decision(
                            decision_source="local_rule:plan_complete",
                            obs_mode=obs_mode,
                            action="COMPLETE",
                            selected_candidate_id=None,
                            skill="idle",
                            params={"reason": "all_subgoals_completed"},
                            user_message=self._terminal_message,
                            wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                            sim_time_s=sim_time_s,
                            count_as_rule=True,
                        )
                    return None  # Advance immediately to next subgoal!

                # Reported SUCCEEDED without physical bay confirmation -> treat as grasp_failed!
                return self._handle_failure_with_bounded_retry(
                    sg_id=sg_id,
                    failure_reason="grasp_failed",
                    explanation_zh_en="抓取未能将目标稳妥放入货仓，重试后仍失败，已安全停机 / Pick did not stow target in cargo bay; stopped safely after bounded retry.",
                    obs_mode=obs_mode,
                    sim_time_s=sim_time_s,
                    t0=t0,
                    allow_retry=True,
                )

            if exec_state.action == "UNLOAD_ENTITY":
                # Verify physical exit from cargo bay AND gripper released!
                ent = entity_by_id.get(exec_state.entity_id or "")
                if ent is not None:
                    exited_bay = (ent.in_bay_slot is None) and (not containment.grasped)
                else:
                    exited_bay = (occupied_count < exec_state.slots_occupied_before) and (not containment.grasped)
                if exited_bay:
                    self._history_tail.append(
                        {
                            "event": "subgoal_completed",
                            "subgoal_id": sg_id,
                            "action": "UNLOAD_ENTITY",
                            "entity_id": exec_state.entity_id,
                            "sim_time_s": round(sim_time_s, 3),
                        }
                    )
                    self._subgoal_idx += 1
                    assert self._plan is not None
                    if self._subgoal_idx >= len(self._plan.subgoals):
                        self._completed = True
                        self._terminal_message = "取出与放置任务全部完成，已原地等待 / Unload subgoals completed; waiting here."
                        self._history_tail.append(
                            {"event": "plan_complete", "task_epoch": self._task_epoch, "sim_time_s": round(sim_time_s, 3)}
                        )
                        return self._emit_decision(
                            decision_source="local_rule:plan_complete",
                            obs_mode=obs_mode,
                            action="COMPLETE",
                            selected_candidate_id=None,
                            skill="idle",
                            params={"reason": "all_subgoals_completed"},
                            user_message=self._terminal_message,
                            wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                            sim_time_s=sim_time_s,
                            count_as_rule=True,
                        )
                    return None  # Advance immediately to next subgoal!

                return self._handle_failure_with_bounded_retry(
                    sg_id=sg_id,
                    failure_reason="unload_failed_still_in_bay",
                    explanation_zh_en="取出后物体仍在货仓或仍被夹持，重试后仍失败，已安全停机 / Target remained in bay or grasped after unload; stopped safely after bounded retry.",
                    obs_mode=obs_mode,
                    sim_time_s=sim_time_s,
                    t0=t0,
                    allow_retry=True,
                )

        # Case C: Terminal Failure / Safety Hold / Persistent Fault
        if goal_status in _TERMINAL_FAILURE_STATUSES:
            self._active_exec = None
            hr_l = hold_reason.lower()
            is_persistent_fault = any(
                tok in hr_l for tok in ("clamp_fault_persists", "persistent", "hardware_fault", "bay_full", "unclampable")
            )
            if is_persistent_fault:
                msg = (
                    f"检测到持续机械/货仓故障 ({hold_reason or goal_status})，已停止重试并安全停机 / "
                    f"Persistent mechanical or bay fault ({hold_reason or goal_status}); stopped safely without infinite retry."
                )
                return self._handle_failure_with_bounded_retry(
                    sg_id=sg_id,
                    failure_reason=hold_reason or "persistent_fault",
                    explanation_zh_en=msg,
                    obs_mode=obs_mode,
                    sim_time_s=sim_time_s,
                    t0=t0,
                    allow_retry=False,
                )
            reason = hold_reason or ("path_blocked" if path_blocked else "execution_failed")
            msg = (
                f"动作执行失败 ({reason})，重试上限已到，已安全停机 / "
                f"Execution failed ({reason}); bounded retry limit reached, stopped safely."
            )
            return self._handle_failure_with_bounded_retry(
                sg_id=sg_id,
                failure_reason=reason,
                explanation_zh_en=msg,
                obs_mode=obs_mode,
                sim_time_s=sim_time_s,
                t0=t0,
                allow_retry=True,
            )

        if goal_status == "CANCELED":
            self._active_exec = None
            return None

        # Still waiting for executor to transition from IDLE on the very first tick after dispatch
        return self._emit_decision(
            decision_source="local_rule:seer_nominal",
            obs_mode=obs_mode,
            action="CONTINUE",
            selected_candidate_id=exec_state.candidate_id,
            skill=exec_state.skill,
            params={"entity_id": exec_state.entity_id, "subgoal_id": sg_id},
            wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
            sim_time_s=sim_time_s,
            count_as_rule=True,
        )

    def _handle_failure_with_bounded_retry(
        self,
        *,
        sg_id: str,
        failure_reason: str,
        explanation_zh_en: str,
        obs_mode: str,
        sim_time_s: float,
        t0: float,
        allow_retry: bool,
    ) -> MidbrainDecision | None:
        self._history_tail.append(
            {
                "event": "execution_failure",
                "subgoal_id": sg_id,
                "reason": failure_reason,
                "sim_time_s": round(sim_time_s, 3),
            }
        )
        retries = self._subgoal_retries.get(sg_id, 0)
        if allow_retry and retries < self.max_retries_per_subgoal:
            self._subgoal_retries[sg_id] = retries + 1
            self._is_recovering = True
            return None  # Fall through to Step 5 for bounded retry
        self._aborted = True
        self._terminal_reason = failure_reason
        self._terminal_message = explanation_zh_en
        return self._emit_decision(
            decision_source="local_rule:bounded_retry_abort",
            obs_mode=obs_mode,
            action="ABORT_EXPLAIN",
            selected_candidate_id=None,
            skill="pause_hold",
            params={"reason": failure_reason, "subgoal_id": sg_id, "retries_used": retries},
            user_message=explanation_zh_en,
            wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
            sim_time_s=sim_time_s,
            count_as_rule=True,
        )

    def _select_and_dispatch_current_subgoal(
        self,
        *,
        obs: Mapping[str, Any],
        entities: Sequence[PerceivedEntity],
        containment: ContainmentState,
        occupied_count: int,
        goal_status: str,
        obs_mode: str,
        sim_time_s: float,
        t0: float,
    ) -> MidbrainDecision:
        assert self._plan is not None
        while self._subgoal_idx < len(self._plan.subgoals):
            subgoal = self._plan.subgoals[self._subgoal_idx]
            sg_op_l = str(subgoal.op).strip().lower()

            # Direct non-entity skills (locomotion, pose nav, scan, posture, arm, clamp, wait) -> 0 extra LLM calls!
            if sg_op_l in _DIRECT_OPS:
                return self._dispatch_direct_subgoal(
                    subgoal=subgoal,
                    obs=obs,
                    occupied_count=occupied_count,
                    obs_mode=obs_mode,
                    sim_time_s=sim_time_s,
                    t0=t0,
                )

            if self.ablation == "mask_instruction":
                eval_plan = TaskIntentPlan(
                    task_epoch=self._plan.task_epoch,
                    raw_instruction="",
                    subgoals=(
                        TaskSubgoal(
                            subgoal_id=subgoal.subgoal_id,
                            op=subgoal.op,
                            target_query="",
                            target_zone=subgoal.target_zone,
                            constraints=(),
                        ),
                    ),
                    forbidden_kinds=(),
                    forbidden_ids=(),
                    on_complete=self._plan.on_complete,
                    decision_source=self._plan.decision_source,
                )
                eval_subgoal = eval_plan.subgoals[0]
            else:
                eval_plan = self._plan
                eval_subgoal = subgoal

            candidates = self.candidate_generator.generate(
                eval_plan, obs, self.manifest, subgoal=eval_subgoal
            )
            self.last_candidates = candidates
            feasible_all = [c for c in candidates if c.feasible]

            scored_feasible, semantic_matches = self.rule_scorer.match_and_score(
                eval_subgoal, candidates, known_entities=entities
            )

            if not scored_feasible:
                diag = self._diagnose_no_feasible_match(
                    subgoal=eval_subgoal,
                    all_candidates=candidates,
                    semantic_matches=semantic_matches,
                    obs_mode=obs_mode,
                    sim_time_s=sim_time_s,
                    t0=t0,
                )
                if diag is None:
                    # Subgoal already physically satisfied (target already in bay) -> advance!
                    self._subgoal_idx += 1
                    continue
                return diag

            # For UNLOAD_ENTITY with an explicit place_on:* destination constraint,
            # verify the target surface entity is visible & resolvable before dispatching!
            if str(eval_subgoal.op).strip().lower() in _UNLOAD_OPS:
                has_place_on = any(str(c).strip().startswith("place_on:") for c in eval_subgoal.constraints)
                if has_place_on:
                    dest_ent = _resolve_place_target_entity(
                        eval_subgoal, entities, exclude_entity_id=scored_feasible[0][1].entity_id
                    )
                    if dest_ent is None:
                        self._asking_player = True
                        self._terminal_reason = "place_target_not_found"
                        self._terminal_message = (
                            f"未在当前视野中找到匹配的目标放置表面（{eval_subgoal.target_zone}），请确认位置 / "
                            f"Could not find a visible destination surface matching {eval_subgoal.target_zone!r}; please clarify."
                        )
                        return self._emit_decision(
                            decision_source="local_rule:clarify_missing",
                            obs_mode=obs_mode,
                            action="ASK_PLAYER",
                            selected_candidate_id=None,
                            skill="pause_hold",
                            params={"reason": "place_target_not_found", "subgoal_id": eval_subgoal.subgoal_id},
                            user_message=self._terminal_message,
                            wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                            sim_time_s=sim_time_s,
                            count_as_rule=True,
                        )

            # Live-model mode: invoke async shared-weight candidate selection when
            # multiple feasible candidates exist or recovering from an anomaly.
            if (
                self.mode == "live_model"
                and self._llm_client is not None
                and self.ablation != "mask_instruction"
                and (len(feasible_all) >= 2 or self._is_recovering)
            ):
                pr = self._pending_plan_reply
                self._pending_plan_reply = None
                rgb_b64 = (
                    encode_rgb_to_b64_jpeg(obs.get("main_rgb"))
                    if (self.send_images_to_llm and obs.get("main_rgb") is not None)
                    else None
                )
                fut = self._llm_client.submit_candidate_select(
                    task_epoch=self._task_epoch,
                    subgoal=subgoal,
                    candidates=candidates,
                    history_tail=self._history_tail[-6:],
                    main_rgb_b64=rgb_b64,
                )
                self._in_flight.append(
                    _InFlightRequest(
                        submitted_epoch=self._task_epoch,
                        kind="candidate_select",
                        future=fut,
                        subgoal=subgoal,
                        candidates=tuple(candidates),
                        submitted_wall_ms=int(time.time() * 1000),
                    )
                )
                hold_or_cont = "PAUSE_HOLD" if (goal_status == "ACTIVE" or containment.grasped) else "CONTINUE"
                if pr is not None:
                    plan_summary = _format_plan_summary(self._plan)
                    full_msg = f"{pr.user_message} | {plan_summary}" if pr.user_message else plan_summary
                    return self._emit_decision(
                        decision_source=f"live_model:{pr.model_id}",
                        obs_mode=obs_mode,
                        action=hold_or_cont,
                        selected_candidate_id=None,
                        skill="pause_hold" if hold_or_cont == "PAUSE_HOLD" else "idle",
                        params={"reason": "intent_parsed_awaiting_candidate_select", "subgoal_id": subgoal.subgoal_id},
                        user_message=full_msg,
                        wall_latency_ms=pr.wall_latency_ms,
                        prompt_tokens=pr.measured_prompt_tokens,
                        completion_tokens=pr.measured_completion_tokens,
                        raw_model_output=pr.raw_output,
                        sim_time_s=sim_time_s,
                        count_as_rule=False,
                    )
                return self._emit_decision(
                    decision_source="local_rule:awaiting_model",
                    obs_mode=obs_mode,
                    action=hold_or_cont,
                    selected_candidate_id=None,
                    skill="pause_hold" if hold_or_cont == "PAUSE_HOLD" else "idle",
                    params={"reason": "awaiting_candidate_select", "subgoal_id": subgoal.subgoal_id},
                    wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    sim_time_s=sim_time_s,
                    count_as_rule=True,
                )

            # Local rule selection (or single-feasible fast path in live_model)
            normal_choice = scored_feasible[0][1]
            final_choice = self._apply_ablation(normal_choice, feasible_all)

            p_tok: int | None = None
            c_tok: int | None = None
            raw_out: str | None = None
            lat_ms = (time.perf_counter() - t0) * 1000.0
            src = "local_rule:scorer"
            count_rule = True
            plan_msg = ""

            if self._pending_plan_reply is not None:
                pr = self._pending_plan_reply
                self._pending_plan_reply = None
                src = f"live_model:{pr.model_id}+local_rule:single_feasible"
                p_tok = pr.measured_prompt_tokens
                c_tok = pr.measured_completion_tokens
                raw_out = pr.raw_output
                lat_ms = pr.wall_latency_ms
                count_rule = False
                base_plan_msg = f"{_format_plan_summary(self._plan)} | 执行 {final_choice.skill}: {final_choice.entity_id}"
                plan_msg = f"{pr.user_message} | {base_plan_msg}" if pr.user_message else base_plan_msg

            return self._dispatch_candidate(
                cand=final_choice,
                subgoal=subgoal,
                obs=obs,
                entities=entities,
                occupied_count=occupied_count,
                decision_source=src,
                obs_mode=obs_mode,
                sim_time_s=sim_time_s,
                wall_latency_ms=lat_ms,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                raw_model_output=raw_out,
                count_as_rule=count_rule,
                user_message=plan_msg,
            )

        # All subgoals satisfied
        self._completed = True
        self._terminal_message = "任务全部完成，已原地等待 / All subgoals completed; waiting here."
        self._history_tail.append(
            {"event": "plan_complete", "task_epoch": self._task_epoch, "sim_time_s": round(sim_time_s, 3)}
        )
        return self._emit_decision(
            decision_source="local_rule:plan_complete",
            obs_mode=obs_mode,
            action="COMPLETE",
            selected_candidate_id=None,
            skill="idle",
            params={"reason": "all_subgoals_completed"},
            user_message=self._terminal_message,
            wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
            sim_time_s=sim_time_s,
            count_as_rule=True,
        )

    def _dispatch_direct_subgoal(
        self,
        *,
        subgoal: TaskSubgoal,
        obs: Mapping[str, Any],
        occupied_count: int,
        obs_mode: str,
        sim_time_s: float,
        t0: float,
    ) -> MidbrainDecision:
        """Dispatch a direct non-entity skill with 0 extra LLM calls."""
        assert self._plan is not None
        sg_op_l = str(subgoal.op).strip().lower()
        p = _extract_subgoal_params(subgoal)
        raw_pose = obs.get("robot_pose_xy_yaw")
        rx = float(raw_pose[0]) if isinstance(raw_pose, (list, tuple)) and len(raw_pose) >= 2 else 0.0
        ry = float(raw_pose[1]) if isinstance(raw_pose, (list, tuple)) and len(raw_pose) >= 2 else 0.0

        params: dict[str, Any] = {"subgoal_id": subgoal.subgoal_id}
        if sg_op_l == "move_relative":
            action = "MOVE_RELATIVE"
            dist_m = max(-10.0, min(10.0, float(p.get("distance_m", 0.0) or 0.0)))
            turn_deg = max(-360.0, min(360.0, float(p.get("turn_deg", 0.0) or 0.0)))
            params["distance_m"] = dist_m
            params["turn_deg"] = turn_deg
            timeout_s = max(16.0, abs(dist_m) / 0.12 + abs(turn_deg) / 20.0 + 10.0)
            action_desc = f"执行 MOVE_RELATIVE: 距离 {dist_m:+.2f} m, 转向 {turn_deg:+.1f}°"
        elif sg_op_l == "navigate_to_pose":
            action = "NAVIGATE_TO_POSE"
            tx = max(-16.0, min(16.0, float(p.get("target_x", 0.0) or 0.0)))
            ty = max(-16.0, min(16.0, float(p.get("target_y", 0.0) or 0.0)))
            yaw_rad: float | None = None
            if p.get("target_yaw_rad") is not None:
                yaw_rad = float(p["target_yaw_rad"])
            elif p.get("target_yaw_deg") is not None:
                yaw_rad = math.radians(float(p["target_yaw_deg"]))
            rev = bool(p.get("reverse", False))
            params["target_xy"] = [tx, ty]
            params["target_yaw_rad"] = yaw_rad
            params["reverse"] = rev
            dist = math.hypot(tx - rx, ty - ry)
            timeout_s = max(24.0, dist / 0.12 + 16.0)
            dir_lbl = "倒车导航" if rev else "导航"
            action_desc = f"执行 NAVIGATE_TO_POSE ({dir_lbl}): ({tx:.2f}, {ty:.2f})"
        elif sg_op_l == "scan_around":
            action = "REOBSERVE_SCAN"
            sweep = float(p.get("yaw_sweep_rad", 1.5) or 1.5)
            params["yaw_sweep_rad"] = sweep
            params["reason"] = "player_scan_request"
            timeout_s = max(12.0, self.dock_timeout_s)
            action_desc = "执行 REOBSERVE_SCAN: 环顾扫描周围环境"
        elif sg_op_l == "set_posture":
            action = "SET_POSTURE"
            posture = str(p.get("posture") or subgoal.target_query or "stand").strip().lower()
            if posture not in ("crouch", "stand"):
                posture = "crouch" if "crouch" in posture or "蹲" in posture else "stand"
            params["posture"] = posture
            timeout_s = max(12.0, self.dock_timeout_s)
            action_desc = f"执行 SET_POSTURE: {'蹲下' if posture == 'crouch' else '站立'} ({posture})"
        elif sg_op_l == "arm_action":
            action = "ARM_ACTION"
            pose = str(p.get("pose") or subgoal.target_query or "home").strip().lower()
            params["pose"] = pose
            timeout_s = max(12.0, self.dock_timeout_s)
            action_desc = f"执行 ARM_ACTION: {pose}"
        elif sg_op_l == "cargo_clamp":
            if not self.manifest.has_active_clamp:
                self._aborted = True
                self._terminal_reason = "no_active_clamp"
                self._terminal_message = "当前角色无主动货仓夹紧装置，无法执行 CARGO_CLAMP / Character has no active cargo clamp."
                return self._emit_decision(
                    decision_source="local_rule:capability_refusal",
                    obs_mode=obs_mode,
                    action="ABORT_EXPLAIN",
                    selected_candidate_id=None,
                    skill="pause_hold",
                    params={"reason": "no_active_clamp", "subgoal_id": subgoal.subgoal_id},
                    user_message=self._terminal_message,
                    wall_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    sim_time_s=sim_time_s,
                    count_as_rule=True,
                )
            action = "CARGO_CLAMP"
            state = str(p.get("state") or subgoal.target_query or "close").strip().lower()
            if state not in ("open", "close"):
                state = "open" if "open" in state or "开" in state else "close"
            params["state"] = state
            timeout_s = max(12.0, self.dock_timeout_s)
            action_desc = f"执行 CARGO_CLAMP: {'打开货仓' if state == 'open' else '夹紧货仓'} ({state})"
        else:  # "wait"
            action = "WAIT"
            dur = max(0.1, min(15.0, float(p.get("duration_s", 2.0) or 2.0)))
            params["duration_s"] = dur
            timeout_s = dur + 5.0
            action_desc = f"执行 WAIT: 原地等待 {dur:.1f} 秒"

        p_tok: int | None = None
        c_tok: int | None = None
        raw_out: str | None = None
        lat_ms = (time.perf_counter() - t0) * 1000.0
        src = "local_rule:direct_skill"
        count_rule = True
        msg = action_desc

        if self._pending_plan_reply is not None:
            pr = self._pending_plan_reply
            self._pending_plan_reply = None
            src = f"live_model:{pr.model_id}"
            p_tok = pr.measured_prompt_tokens
            c_tok = pr.measured_completion_tokens
            raw_out = pr.raw_output
            lat_ms = pr.wall_latency_ms
            count_rule = False
            base_msg = f"{_format_plan_summary(self._plan)} | {action_desc}"
            msg = f"{pr.user_message} | {base_msg}" if pr.user_message else base_msg

        self._active_exec = _ActiveExecution(
            subgoal_id=subgoal.subgoal_id,
            candidate_id=None,
            entity_id=None,
            action=action,
            skill=action,
            target_pos_world_m=None,
            bay_slot=None,
            dispatch_sim_s=sim_time_s,
            slots_occupied_before=occupied_count,
            subgoal_op=sg_op_l,
            timeout_s=timeout_s,
        )
        self._is_recovering = False
        self._history_tail.append(
            {
                "event": "dispatch",
                "subgoal_id": subgoal.subgoal_id,
                "action": action,
                "params": dict(params),
                "sim_time_s": round(sim_time_s, 3),
            }
        )
        return self._emit_decision(
            decision_source=src,
            obs_mode=obs_mode,
            action=action,
            selected_candidate_id=None,
            skill=action,
            params=params,
            user_message=msg,
            wall_latency_ms=lat_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_model_output=raw_out,
            sim_time_s=sim_time_s,
            count_as_rule=count_rule,
        )

    def get_metrics(self) -> dict[str, Any]:
        """Return honest runtime metrics (never fabricates tokens when ``model_calls == 0``)."""
        lats = sorted(self._latencies_ms)
        mean_lat = sum(lats) / len(lats) if lats else 0.0
        p95_lat = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0
        return {
            "mode": self.mode,
            "ablation": self.ablation,
            "task_epoch": self._task_epoch,
            "cmd_seq": self._cmd_seq,
            "model_calls": self.model_calls,
            "rule_decisions": self.rule_decisions,
            "stale_replies_dropped": self.stale_replies_dropped,
            "prompt_tokens": self.total_prompt_tokens if self._any_measured_tokens else None,
            "completion_tokens": self.total_completion_tokens if self._any_measured_tokens else None,
            "mean_wall_latency_ms": round(mean_lat, 4),
            "p95_wall_latency_ms": round(p95_lat, 4),
            "decision_log_entries": len(self.decision_log),
            "completed": self._completed,
            "aborted": self._aborted,
            "asking_player": self._asking_player,
            "paused": self._paused,
            "terminal_reason": self._terminal_reason,
        }
