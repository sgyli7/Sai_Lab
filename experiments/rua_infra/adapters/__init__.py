"""Robot and Arena Adapters for Three-Layer RUA Infra."""

from .goose_v3_bridge import (
    goose_loco_manip_to_containment,
    goose_loco_manip_to_rua_sideband,
    goose_sys15_to_rua_snapshot,
    goose_v3_capability_manifest,
    make_goose_beak_ee_goal_dict,
    rua_goal_to_goose_action_goal_dict,
    rua_snapshot_to_goose_sys15,
)
from .sai001_adapter import Sai001Adapter
from .sai001_arena import ArenaConfig, Sai001RuaArena, resolve_sai_labs_root, resolve_sai_robots_root
from .sai001_workshop_env import (
    DEFAULT_WORKSHOP_PROPS,
    THIN_ROD_18MM_SPEC,
    Sai001WorkshopEnv,
    WorkshopPropSpec,
    build_workshop_xml,
)

__all__ = [
    "ArenaConfig",
    "DEFAULT_WORKSHOP_PROPS",
    "Sai001Adapter",
    "Sai001RuaArena",
    "Sai001WorkshopEnv",
    "THIN_ROD_18MM_SPEC",
    "WorkshopPropSpec",
    "build_workshop_xml",
    "goose_loco_manip_to_containment",
    "goose_loco_manip_to_rua_sideband",
    "goose_sys15_to_rua_snapshot",
    "goose_v3_capability_manifest",
    "make_goose_beak_ee_goal_dict",
    "resolve_sai_labs_root",
    "resolve_sai_robots_root",
    "rua_goal_to_goose_action_goal_dict",
    "rua_snapshot_to_goose_sys15",
]
