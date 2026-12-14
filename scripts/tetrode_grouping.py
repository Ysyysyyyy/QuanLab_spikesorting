"""Official ProbeInterface-backed custom tetrode channel grouping utilities.

Standalone module (zero `neuroflow_ephys` or `PyQt5` top-level imports; `probeinterface`
imported lazily) so both `in_vivo_ephys_suite/scripts/`, `src/neuroflow_ephys/probes/`,
and the flat `v1.x` / `invivo_ephys_preprocessing.zip` distribution can share the exact
same grouping logic.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np


def default_tetrode_groups(n_channels: int) -> list[list[int]]:
    """Return canonical contiguous 0-based 4-wire tetrode groups: `[[0,1,2,3], [4,5,6,7], ...]`."""
    n_ch = int(n_channels)
    if n_ch <= 0 or n_ch % 4 != 0:
        raise ValueError(f"Default tetrode grouping requires positive channel count divisible by 4, got {n_ch}.")
    return [[4 * t + w for w in range(4)] for t in range(n_ch // 4)]


def parse_channel_groups_spec(
    spec: str | list[list[int]] | tuple[tuple[int, ...], ...],
    *,
    index_base: int = 0,
    n_channels: int | None = None,
    min_group_size: int = 2,
    max_group_size: int | None = None,
) -> list[list[int]]:
    """Parse and validate custom tetrode channel groups into canonical sorted 0-based lists.

    Examples:
        `parse_channel_groups_spec("1,2,4,5; 0,3,6,7", index_base=0)` -> `[[1, 2, 4, 5], [0, 3, 6, 7]]`
        `parse_channel_groups_spec("2,3,5,6; 1,4,7,8", index_base=1)` -> `[[1, 2, 4, 5], [0, 3, 6, 7]]`
    """
    if index_base not in (0, 1):
        raise ValueError(f"channel_index_base must be 0 or 1, got {index_base}.")

    raw_groups: list[list[int]] = []
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            raise ValueError("channel_groups specification is empty.")
        # Split groups by semicolon or newline
        chunks = [c.strip() for c in re.split(r"[;\r\n]+", text) if c.strip()]
        for chunk in chunks:
            tokens = [t.strip() for t in re.split(r"[,\s]+", chunk) if t.strip()]
            if not tokens:
                continue
            try:
                nums = [int(tok) for tok in tokens]
            except ValueError as exc:
                raise ValueError(f"Invalid integer channel in group {chunk!r}: {exc}") from exc
            raw_groups.append(nums)
    elif isinstance(spec, (list, tuple)):
        for grp in spec:
            if not isinstance(grp, (list, tuple)):
                raise ValueError(f"Each channel group must be a list/tuple of ints, got {type(grp).__name__}.")
            raw_groups.append([int(c) for c in grp])
    else:
        raise TypeError(f"channel_groups must be a string or list[list[int]], got {type(spec).__name__}.")

    if not raw_groups:
        raise ValueError("No valid channel groups found.")

    parsed: list[list[int]] = []
    seen_channels: dict[int, int] = {}
    for g_idx, grp in enumerate(raw_groups):
        if len(grp) < min_group_size:
            raise ValueError(
                f"Tetrode group #{g_idx + 1} has {len(grp)} channel(s), minimum required is {min_group_size}."
            )
        if max_group_size is not None and len(grp) > max_group_size:
            raise ValueError(
                f"Tetrode group #{g_idx + 1} has {len(grp)} channel(s), maximum allowed is {max_group_size}."
            )
        zero_grp: list[int] = []
        for raw_ch in grp:
            ch = int(raw_ch) - int(index_base)
            if ch < 0:
                raise ValueError(
                    f"Channel {raw_ch} (with index_base={index_base}) maps to negative 0-based index {ch}."
                )
            if n_channels is not None and ch >= int(n_channels):
                raise ValueError(
                    f"Channel {raw_ch} (0-based {ch}) is out of range for {n_channels} channels "
                    f"(valid {index_base}..{n_channels - 1 + index_base})."
                )
            if ch in seen_channels:
                prev_g = seen_channels[ch]
                raise ValueError(
                    f"Duplicate channel {raw_ch} (0-based {ch}) assigned to both group #{prev_g + 1} and group #{g_idx + 1}."
                )
            seen_channels[ch] = g_idx
            zero_grp.append(ch)
        parsed.append(sorted(zero_grp))

    return parsed


def format_channel_groups_spec(groups: list[list[int]], *, index_base: int = 0) -> str:
    """Format canonical 0-based `groups` into semicolon-separated string."""
    if index_base not in (0, 1):
        raise ValueError(f"index_base must be 0 or 1, got {index_base}.")
    return "; ".join(",".join(str(int(c) + index_base) for c in g) for g in groups)


def _wire_offsets_for_group(n_wires: int, pitch: float) -> np.ndarray:
    """Return `(n_wires, 2)` local contact offsets in micrometers."""
    if n_wires == 4:
        return np.array(
            [[0.0, 0.0], [pitch, 0.0], [0.0, pitch], [pitch, pitch]],
            dtype=np.float32,
        )
    radius = max(float(pitch) * 0.65, 8.0)
    angles = np.linspace(0.0, 2.0 * math.pi, n_wires, endpoint=False)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)]).astype(np.float32)


def build_tetrode_probegroup(
    groups: list[list[int]],
    *,
    pitch: float = 25.0,
    inter_tetrode_spacing: float = 300.0,
):
    """Build an official `probeinterface.ProbeGroup` with one `Probe` per tetrode group."""
    import probeinterface as pi

    if not groups:
        raise ValueError("Cannot build ProbeGroup from empty groups.")
    eff_spacing = max(float(pitch) * 10.0, float(inter_tetrode_spacing))
    pg = pi.ProbeGroup()
    for t_idx, grp in enumerate(groups):
        y_base = float(t_idx) * eff_spacing
        offsets = _wire_offsets_for_group(len(grp), float(pitch))
        pos = offsets + np.array([[0.0, y_base]], dtype=np.float32)
        probe = pi.Probe(ndim=2, si_units="um")
        probe.set_contacts(
            positions=pos,
            shapes="circle",
            shape_params={"radius": 5.0},
            shank_ids=np.full(len(grp), t_idx, dtype=np.int32),
        )
        probe.create_auto_shape(probe_type="rect")
        probe.set_device_channel_indices(np.asarray(grp, dtype=np.int32))
        pg.add_probe(probe)
    return pg


def load_probegroup_from_file(probe_file: str | Path):
    """Load an official ProbeInterface `.json` or `.prb` file preserving all probes."""
    import probeinterface as pi

    p_obj = Path(probe_file).expanduser()
    if not p_obj.is_file():
        raise FileNotFoundError(f"Custom probe file not found: {probe_file}")
    p_str = str(p_obj)
    return pi.read_prb(p_str) if p_str.lower().endswith(".prb") else pi.read_probeinterface(p_str)


def save_tetrode_probegroup(pg, out_path: str | Path) -> Path:
    """Save an official `ProbeGroup` as `.json` (ProbeInterface) or `.prb`."""
    import probeinterface as pi

    p_obj = Path(out_path).expanduser()
    p_obj.parent.mkdir(parents=True, exist_ok=True)
    if p_obj.suffix.lower() == ".prb":
        pi.write_prb(str(p_obj), pg)
    else:
        pi.write_probeinterface(str(p_obj), pg)
    return p_obj


def extract_tetrode_groups_from_probegroup(pg) -> list[list[int]]:
    """Extract sorted 0-based device channel groups from an official `ProbeGroup`."""
    probes = list(getattr(pg, "probes", []))
    if not probes:
        raise ValueError("ProbeGroup contains no probes.")

    groups: list[list[int]] = []
    if len(probes) > 1:
        for pr in probes:
            dev = getattr(pr, "device_channel_indices", None)
            if dev is None:
                n_c = pr.get_contact_count()
                raise ValueError(f"Probe with {n_c} contacts is missing device_channel_indices.")
            chans = sorted(int(c) for c in dev if int(c) >= 0)
            if chans:
                groups.append(chans)
    else:
        pr = probes[0]
        n_c = pr.get_contact_count()
        dev = getattr(pr, "device_channel_indices", None)
        dev_arr = [int(c) for c in dev] if dev is not None else list(range(n_c))
        shanks = getattr(pr, "shank_ids", None)
        if shanks is not None and len(shanks) == len(dev_arr):
            by_shank: dict[str, list[int]] = {}
            order: list[str] = []
            for ch, sh in zip(dev_arr, shanks):
                if ch < 0:
                    continue
                sk = str(sh)
                if sk not in by_shank:
                    by_shank[sk] = []
                    order.append(sk)
                by_shank[sk].append(ch)
            for sk in order:
                groups.append(sorted(by_shank[sk]))
        else:
            valid = [c for c in dev_arr if c >= 0]
            if len(valid) % 4 != 0:
                raise ValueError(
                    f"Single-probe file has no shank_ids and {len(valid)} mapped channels (not divisible by 4)."
                )
            groups = [sorted(valid[i : i + 4]) for i in range(0, len(valid), 4)]

    # Re-validate uniqueness across extracted groups
    seen: set[int] = set()
    for g_idx, g in enumerate(groups):
        for c in g:
            if c in seen:
                raise ValueError(f"Channel {c} appears in multiple groups inside ProbeGroup (group #{g_idx + 1}).")
            seen.add(c)
    if not groups:
        raise ValueError("No valid channel groups extracted from ProbeGroup.")
    return groups


def resolve_tetrode_groups(
    *,
    n_channels: int,
    probe_file: str | Path | None = None,
    channel_groups: str | list[list[int]] | None = None,
    channel_index_base: int = 0,
    min_group_size: int = 2,
    max_group_size: int | None = None,
    pitch: float = 25.0,
    inter_tetrode_spacing: float = 300.0,
):
    """Resolve `(groups_0based, official_probegroup)` from defaults, `--channel-groups`, or `--probe-file`."""
    if probe_file and channel_groups:
        raise ValueError("Specify either `probe_file` OR `channel_groups`, not both.")

    if probe_file:
        pg = load_probegroup_from_file(probe_file)
        groups = extract_tetrode_groups_from_probegroup(pg)
        validated = parse_channel_groups_spec(
            groups,
            index_base=0,
            n_channels=n_channels,
            min_group_size=min_group_size,
            max_group_size=max_group_size,
        )
        return validated, pg

    if channel_groups:
        groups = parse_channel_groups_spec(
            channel_groups,
            index_base=channel_index_base,
            n_channels=n_channels,
            min_group_size=min_group_size,
            max_group_size=max_group_size,
        )
        pg = build_tetrode_probegroup(groups, pitch=pitch, inter_tetrode_spacing=inter_tetrode_spacing)
        return groups, pg

    groups = default_tetrode_groups(n_channels)
    pg = build_tetrode_probegroup(groups, pitch=pitch, inter_tetrode_spacing=inter_tetrode_spacing)
    return groups, pg


def build_snippet_phy_layout(
    groups: list[list[int]],
    *,
    n_channels: int,
    pitch: float = 25.0,
    inter_tetrode_spacing: float = 300.0,
) -> dict[str, Any]:
    """Build 4-slot snippet layout & single `Probe` for Phy export and `.plx` snippet sorters.

    For default groups (`[[0,1,2,3], [4,5,6,7], ...]`), output coordinates, `channel_shanks`,
    and 4-wire channel lists match the legacy 64-channel layout bit-for-bit.
    For 2-3 wire groups, unused channel indices are allocated as zero-baseline padded slots
    and sorted ascending alongside real channels so `ChannelSparsity` and `pc_feature_ind`
    stay strictly aligned.
    """
    import probeinterface as pi

    all_real = {c for g in groups for c in g}
    n_channels_eff = max(int(n_channels), (max(all_real) + 1) if all_real else 0)
    used_for_slots = set(all_real)

    def _alloc_pad_channel() -> int:
        nonlocal n_channels_eff
        for cand in range(n_channels_eff):
            if cand not in used_for_slots:
                used_for_slots.add(cand)
                return cand
        cand = n_channels_eff
        n_channels_eff += 1
        used_for_slots.add(cand)
        return cand

    tetrode_slots: list[dict[str, Any]] = []
    for t_idx, grp in enumerate(groups):
        real_chans = sorted(int(c) for c in grp)
        real_set = set(real_chans)
        pad_chans = [_alloc_pad_channel() for _ in range(max(0, 4 - len(real_chans)))]
        phy_chans_4 = sorted(real_chans + pad_chans)
        slot_phys_chans = [(ch + 1 if ch in real_set else None) for ch in phy_chans_4]
        tetrode_slots.append(
            {
                "t_idx": t_idx,
                "real_phy_chans": real_chans,
                "phy_chans_4": phy_chans_4,
                "slot_phys_chans": slot_phys_chans,
            }
        )

    eff_spacing = max(float(pitch) * 10.0, float(inter_tetrode_spacing))
    positions = np.zeros((n_channels_eff, 2), dtype=np.float32)
    shanks = np.full(n_channels_eff, -1, dtype=np.int32)
    wire_offsets = _wire_offsets_for_group(4, float(pitch))

    assigned_in_slots: set[int] = set()
    for slot in tetrode_slots:
        t_idx = int(slot["t_idx"])
        y_base = float(t_idx) * eff_spacing
        for w_idx, ch in enumerate(slot["phy_chans_4"]):
            positions[ch] = [wire_offsets[w_idx, 0], y_base + wire_offsets[w_idx, 1]]
            shanks[ch] = t_idx
            assigned_in_slots.add(ch)

    for ch in range(n_channels_eff):
        if ch not in assigned_in_slots:
            positions[ch] = [-200.0, float(ch) * 10.0]
            shanks[ch] = -1

    probe = pi.Probe(ndim=2, si_units="um")
    probe.set_contacts(
        positions=positions,
        shapes="circle",
        shape_params={"radius": 5.0},
        shank_ids=shanks,
    )
    probe.set_device_channel_indices(np.arange(n_channels_eff, dtype=np.int32))
    pg = pi.ProbeGroup()
    pg.add_probe(probe)

    return {
        "n_channels_eff": n_channels_eff,
        "probe": probe,
        "probegroup": pg,
        "channel_shanks": shanks,
        "tetrode_slots": tetrode_slots,
    }
