from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

@dataclass
class FeatureMetadata:
    base_feature_names: List[str]
    per_slot_feature_names: List[str]
    base_slice: slice
    slot_slices: List[slice]

def get_feature_metadata(env) -> FeatureMetadata:
    base_feature_names = ['time_sin', 'time_cos', *[f'dow_{i}' for i in range(7)], 'price_usd_per_kwh', 'site_load_kw']
    v2g = bool(getattr(env, 'v2g_enabled', False))
    if v2g:
        per_slot_feature_names = ['remaining_kwh', 'time_to_deadline_hr', 'max_port_kw', 'connected', 'capacity_norm', 'soc']
    else:
        per_slot_feature_names = ['remaining_kwh', 'time_to_deadline_hr', 'max_port_kw', 'connected']
    base_dim = len(base_feature_names)
    per_slot_dim = len(per_slot_feature_names)
    k_slots = int(getattr(env, 'k_slots', 0))
    base_slice = slice(0, base_dim)
    slot_slices: List[slice] = []
    start = base_dim
    for _ in range(k_slots):
        slot_slices.append(slice(start, start + per_slot_dim))
        start += per_slot_dim
    return FeatureMetadata(base_feature_names=base_feature_names, per_slot_feature_names=per_slot_feature_names, base_slice=base_slice, slot_slices=slot_slices)