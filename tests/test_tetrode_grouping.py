"""Tests for official ProbeInterface-backed custom tetrode channel grouping."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
PROBES_DIR = Path(__file__).resolve().parents[1] / "src" / "neuroflow_ephys" / "probes"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tetrode_grouping import (  # noqa: E402
    build_snippet_phy_layout,
    build_tetrode_probegroup,
    default_tetrode_groups,
    extract_tetrode_groups_from_probegroup,
    format_channel_groups_spec,
    load_probegroup_from_file,
    parse_channel_groups_spec,
    resolve_tetrode_groups,
    save_tetrode_probegroup,
)


def test_tetrode_grouping_module_parity() -> None:
    """Keep standalone `scripts/tetrode_grouping.py` identical to `probes/tetrode_grouping.py`."""
    s_bytes = (SCRIPTS_DIR / "tetrode_grouping.py").read_bytes().replace(b"\r\n", b"\n")
    p_bytes = (PROBES_DIR / "tetrode_grouping.py").read_bytes().replace(b"\r\n", b"\n")
    assert s_bytes == p_bytes


def test_parse_channel_groups_and_validation() -> None:
    assert default_tetrode_groups(8) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert parse_channel_groups_spec("1,2,4,5; 0,3,6,7", index_base=0, n_channels=8) == [
        [1, 2, 4, 5],
        [0, 3, 6, 7],
    ]
    assert parse_channel_groups_spec("2,3,5,6\n1,4,7,8", index_base=1, n_channels=8) == [
        [1, 2, 4, 5],
        [0, 3, 6, 7],
    ]
    assert format_channel_groups_spec([[1, 2, 4, 5], [0, 3, 6, 7]], index_base=1) == "2,3,5,6; 1,4,7,8"

    # Duplicate channel
    with pytest.raises(ValueError, match="Duplicate"):
        parse_channel_groups_spec("1,2,4,5; 1,3,6,7", index_base=0, n_channels=8)

    # Out-of-range channel
    with pytest.raises(ValueError, match="out of range"):
        parse_channel_groups_spec("1,2,4,8", index_base=0, n_channels=8)

    # Too few wires
    with pytest.raises(ValueError, match="minimum required"):
        parse_channel_groups_spec("1; 0,3,6,7", index_base=0, n_channels=8, min_group_size=2)


def test_snippet_phy_layout_default_custom_and_3wire(tmp_path: Path) -> None:
    pytest.importorskip("probeinterface")

    # 1. Default 8ch
    layout_def = build_snippet_phy_layout([[0, 1, 2, 3], [4, 5, 6, 7]], n_channels=8, pitch=25.0)
    assert layout_def["n_channels_eff"] == 8
    assert layout_def["channel_shanks"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert layout_def["tetrode_slots"][0]["phy_chans_4"] == [0, 1, 2, 3]
    assert layout_def["tetrode_slots"][0]["slot_phys_chans"] == [1, 2, 3, 4]

    # 2. Custom non-contiguous [1,2,4,5] & [0,3,6,7]
    layout_cust = build_snippet_phy_layout([[1, 2, 4, 5], [0, 3, 6, 7]], n_channels=8, pitch=25.0)
    assert layout_cust["n_channels_eff"] == 8
    assert layout_cust["channel_shanks"].tolist() == [1, 0, 0, 1, 0, 0, 1, 1]
    assert layout_cust["tetrode_slots"][0]["phy_chans_4"] == [1, 2, 4, 5]
    assert layout_cust["tetrode_slots"][0]["slot_phys_chans"] == [2, 3, 5, 6]
    assert layout_cust["tetrode_slots"][1]["phy_chans_4"] == [0, 3, 6, 7]

    # 3. 3-wire broken tetrode [1,2,4] + [0,3,6,7] on 8ch -> borrows unused ch 5 as padded slot
    layout_3w = build_snippet_phy_layout([[1, 2, 4], [0, 3, 6, 7]], n_channels=8, pitch=25.0)
    s0 = layout_3w["tetrode_slots"][0]
    assert s0["real_phy_chans"] == [1, 2, 4]
    assert s0["phy_chans_4"] == [1, 2, 4, 5]
    assert s0["slot_phys_chans"] == [2, 3, 5, None]


def test_official_probeinterface_json_prb_and_spikeinterface_split(tmp_path: Path) -> None:
    pytest.importorskip("probeinterface")
    pytest.importorskip("spikeinterface")
    import spikeinterface.core as sc
    from neuroflow_ephys.config.models import ProbeConfig
    from neuroflow_ephys.probes.builders import attach_probe, build_probe

    groups = [[1, 2, 4, 5], [0, 3, 6, 7]]
    pg = build_tetrode_probegroup(groups, pitch=25.0, inter_tetrode_spacing=300.0)

    # JSON & PRB roundtrip
    json_p = save_tetrode_probegroup(pg, tmp_path / "mouse09.json")
    prb_p = save_tetrode_probegroup(pg, tmp_path / "mouse09.prb")
    assert extract_tetrode_groups_from_probegroup(load_probegroup_from_file(json_p)) == groups
    assert extract_tetrode_groups_from_probegroup(load_probegroup_from_file(prb_p)) == groups

    # Conflict guard if both probe_file and channel_groups passed
    with pytest.raises(ValueError, match="not both"):
        resolve_tetrode_groups(n_channels=8, probe_file=json_p, channel_groups="1,2,4,5;0,3,6,7")

    # Verify SpikeInterface recording split_by("group") respects non-contiguous channel mapping
    rng = np.random.default_rng(1)
    traces = rng.normal(0, 1.0, size=(2000, 8)).astype(np.float32)
    for cfg in (
        ProbeConfig(kind="tetrode", probe_pitch=25.0, channel_groups="1,2,4,5;0,3,6,7"),
        ProbeConfig(kind="tetrode", probe_pitch=25.0, probe_file=str(json_p)),
        ProbeConfig(kind="tetrode", probe_pitch=25.0, probe_file=str(prb_p)),
    ):
        rec = sc.NumpyRecording(traces, sampling_frequency=20000.0)
        probe_obj = build_probe(cfg, 8)
        rec = attach_probe(rec, probe_obj)
        splits = rec.split_by("group")
        assert list(splits[0].get_channel_ids()) == [1, 2, 4, 5]
        assert list(splits[1].get_channel_ids()) == [0, 3, 6, 7]
        assert np.array_equal(rec.get_property("group"), rec.get_property("shank_id"))
