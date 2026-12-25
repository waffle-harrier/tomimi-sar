"""Unit tests for Sentinel-1 Level-0 Stripmap validation, checksums, and decoding (M2)."""

from __future__ import annotations

import pandas as pd
import pytest

from golden.rda.sentinel1 import (
    compute_sha256,
    extract_effective_velocity,
    load_sentinel1_stripmap,
    verify_product_name_is_stripmap,
)


def test_rejects_iw_ew_product_names():
    with pytest.raises(ValueError, match="out of scope"):
        verify_product_name_is_stripmap("S1A_IW_RAW__0SDV_20230101T000000.SAFE")
    with pytest.raises(ValueError, match="out of scope"):
        verify_product_name_is_stripmap("S1A_EW_RAW__0SDH_20230101T000000.SAFE")
    verify_product_name_is_stripmap("S1A_S1_RAW__0SDH_20230101T000000.SAFE")


def test_sha256_and_ephemeris(tmp_path):
    f = tmp_path / "sample.bin"
    f.write_bytes(b"sentinel1-stripmap-test")
    digest = compute_sha256(f)
    assert len(digest) == 64

    eph = pd.DataFrame(
        {
            "X-axis position ECEF": [7064000.0],
            "Y-axis position ECEF": [0.0],
            "Z-axis position ECEF": [0.0],
            "X-axis velocity ECEF": [0.0],
            "Y-axis velocity ECEF": [7550.0],
            "Z-axis velocity ECEF": [0.0],
        }
    )
    vr = extract_effective_velocity(eph, 850_000.0)
    assert 7000.0 < vr < 7400.0


def test_load_sentinel1_rejects_tops_swath(monkeypatch, tmp_path):
    dat = tmp_path / "s1a-s1-raw-s-hh-20230101.dat"
    dat.write_bytes(b"\x00" * 64)

    class FakeL0Tops:
        def __init__(self, _fn: str) -> None:
            pass

        def get_chunks_summary(self):
            return {"echo_swath_10": [0], "echo_swath_11": [1]}

    monkeypatch.setattr("golden.rda.sentinel1.s1.Level0File", FakeL0Tops)
    with pytest.raises(ValueError, match="out of scope"):
        load_sentinel1_stripmap(dat)


def test_load_sentinel1_stripmap_mocked(monkeypatch, tmp_path):
    import numpy as np

    dat = tmp_path / "s1a-s3-raw-s-vh-20230101.dat"
    dat.write_bytes(b"\x01\x02\x03\x04")

    class FakeL0SM:
        def __init__(self, _fn: str) -> None:
            self.ephemeris = pd.DataFrame(
                {
                    "X-axis position ECEF": [7064000.0],
                    "Y-axis position ECEF": [0.0],
                    "Z-axis position ECEF": [0.0],
                    "X-axis velocity ECEF": [0.0],
                    "Y-axis velocity ECEF": [7550.0],
                    "Z-axis velocity ECEF": [0.0],
                }
            )

        def get_chunks_summary(self):
            return {"echo": [0]}

        def get_acquisition_chunk_constants(self, cid: int):
            return {"swath_num": 3, "pri": 1.0 / 1700.0, "swst": 5.3e-3}

        def get_acquisition_chunk_metadata(self, cid: int):
            return pd.DataFrame(
                {
                    "Range Decimation": [1],
                    "Tx Pulse Length": [4.0e-6],
                    "Tx Pulse Ramp Rate": [1.5e13],
                }
            )

        def get_acquisition_chunk_data(self, cid: int):
            return np.zeros((256, 512), dtype=np.complex64)

    monkeypatch.setattr("golden.rda.sentinel1.s1.Level0File", FakeL0SM)
    blk = load_sentinel1_stripmap(dat, max_az=256, max_range=512)
    assert blk.swath_num == 3
    assert blk.raw_iq.shape == (256, 512)
    assert abs(blk.params.prf - 1700.0) < 1e-6
    assert len(blk.sha256) == 64
