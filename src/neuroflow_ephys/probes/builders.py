"""Build and attach ProbeInterface geometries for silicon probes and microwire tetrodes."""

from __future__ import annotations

import numpy as np
import spikeinterface.full as si
from probeinterface import Probe, ProbeGroup, generate_linear_probe

from ..config.models import ProbeConfig
from .tetrode_grouping import load_probegroup_from_file, resolve_tetrode_groups


def _load_custom_probe(probe_file: str, kind: str, n_channels: int) -> Probe | ProbeGroup:
    pg = load_probegroup_from_file(probe_file)
    if len(pg.probes) == 1:
        probe = pg.probes[0]
        if kind == "tetrode" and probe.shank_ids is None and n_channels % 4 == 0:
            probe.set_shank_ids(np.arange(probe.get_contact_count(), dtype=np.int32) // 4)
        return probe
    return pg


def build_probe(cfg: ProbeConfig, num_channels: int) -> Probe | ProbeGroup:
    """Build or load a ProbeInterface Probe / ProbeGroup matching `ProbeConfig`."""
    if cfg.probe_file:
        return _load_custom_probe(cfg.probe_file, cfg.kind, num_channels)

    if cfg.kind == "tetrode":
        _, pg = resolve_tetrode_groups(
            n_channels=num_channels,
            channel_groups=cfg.channel_groups,
            channel_index_base=cfg.channel_index_base,
            min_group_size=2,
            max_group_size=None,
            pitch=float(cfg.probe_pitch),
            inter_tetrode_spacing=float(cfg.inter_tetrode_spacing),
        )
        return pg

    if cfg.probe_type == "linear":
        probe = generate_linear_probe(num_elec=num_channels, ypitch=float(cfg.probe_pitch))
    elif cfg.probe_type == "staggered":
        positions = []
        pitch = float(cfg.probe_pitch)
        for i in range(num_channels):
            col = i % 2
            row = i // 2
            positions.append([col * 32.0, row * pitch + (col * (pitch / 2.0))])
        probe = Probe(ndim=2)
        probe.set_contacts(positions=np.array(positions), shapes="circle", shape_params={"radius": 6.0})
    else:
        raise ValueError(f"Unknown silicon probe type: {cfg.probe_type}")

    probe.create_auto_shape(probe_type="rect")
    probe.set_device_channel_indices(np.arange(num_channels))
    return probe


def attach_probe(rec: si.BaseRecording, probe_or_pg: Probe | ProbeGroup) -> si.BaseRecording:
    """Attach ProbeInterface geometry and synchronize `group` / `shank_id` in mapped channel order."""
    if isinstance(probe_or_pg, ProbeGroup):
        group_mode = "by_probe" if len(probe_or_pg.probes) > 1 else "by_shank"
        res = rec.set_probegroup(probe_or_pg, group_mode=group_mode)
    else:
        group_mode = "by_shank" if probe_or_pg.shank_ids is not None else "by_probe"
        res = rec.set_probe(probe_or_pg, group_mode=group_mode)
    if res is not None:
        rec = res
    # Never overwrite `group` with unmapped contact-order shank_ids; mirror mapped `group` -> `shank_id`.
    if "group" in rec.get_property_keys():
        rec.set_property("shank_id", rec.get_property("group"))
    return rec
