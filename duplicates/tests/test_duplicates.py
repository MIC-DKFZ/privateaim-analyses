# SPDX-FileCopyrightText: Copyright 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
import hashlib
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the analysis modules live in the parent folder
from analysis import calculate_hash, find_duplicates

# SHA-256 of the hash bits of synthetic_volume() with hash version 2, the same value as with the MIC-DCT
# Duplicate Check (generate_hash.py). If it changes after a package update, hashes are no longer comparable.
REFERENCE_SHA256 = "6a540964efdc78717de8cc6dec2f843d495ceeac00c7cccff7eeeccbb871373e"


def synthetic_volume():
    z, y, x = np.meshgrid(np.arange(20), np.arange(24), np.arange(28), indexing="ij")
    return (np.sin(x / 3.0) + np.cos(y / 4.0) + z / 10.0).astype(np.float32)


def padded_volume():
    """synthetic_volume() inside a constant fill value, as in resampled or padded images."""
    volume = np.full((30, 40, 44), -1024, dtype=np.float32)
    volume[5:25, 8:32, 9:37] = synthetic_volume()
    return volume


def sha256(hash_bits):
    return hashlib.sha256("".join(str(int(bit)) for bit in hash_bits.tolist()).encode()).hexdigest()


def test_hash_matches_reference():
    assert sha256(calculate_hash(synthetic_volume())) == REFERENCE_SHA256


def test_padding_is_cropped_away():
    assert np.array_equal(calculate_hash(padded_volume()), calculate_hash(synthetic_volume()))


def test_empty_hash_is_not_compared(tmp_path, monkeypatch):
    import analysis

    monkeypatch.setattr(analysis, "calculate_hash", lambda img: np.zeros(4096, dtype=np.uint8))  # as for a blank image
    results, hashes = {}, {}
    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": synthetic_volume()})}]
    analyzer().hash_images(data, ["images.tar"], "case", results, hashes)
    assert hashes == {} and results["case-0001"]["basic_error"].startswith("Empty hash")


def test_constant_image_is_hashed_uncropped():
    assert calculate_hash(np.zeros((8, 8, 8), dtype=np.float32)).shape == (4096,)


def test_duplicates_up_to_threshold_only():
    a = calculate_hash(synthetic_volume())
    b, c = a.copy(), a.copy()
    b[:100] ^= 1
    c[:101] ^= 1
    found = find_duplicates({"a": a, "b": b, "c": c}, distance_threshold=100)  # inclusive, as in MIC-DCT
    assert found["a"] == {"b": 100}
    assert found["b"] == {"a": 100, "c": 1}
    assert found["c"] == {"b": 1}


def analyzer(**overrides):
    import analysis

    self = object.__new__(analysis.MyAnalyzer)  # a stub instead of a FLAME node
    self.flame = types.SimpleNamespace(get_id=lambda: "node-1", save_intermediate_data=lambda *args, **kwargs: None)
    self.image_data, self.reference_data = "images.tar", "reference_images.tar"
    self.distance_threshold, self.file_endings = 100, [".nii.gz"]
    self.report_file_names = False
    vars(self).update(overrides)
    return self


def tar_bytes(tmp_path, volumes, link=False):
    import io
    import tarfile

    import SimpleITK as sitk

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, volume in volumes.items():
            sitk.WriteImage(sitk.GetImageFromArray(volume), str(tmp_path / name))
            tar.add(tmp_path / name, arcname=name)
        if link:
            info = tarfile.TarInfo("link.nii.gz")
            info.type, info.linkname = tarfile.SYMTYPE, "a.nii.gz"
            tar.addfile(info)
    return buffer.getvalue()


def test_broken_reference_archive_keeps_image_results(tmp_path):
    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": synthetic_volume(), "b.nii.gz": padded_volume()}),
             "reference_images.tar": tar_bytes(tmp_path, {"c.nii.gz": synthetic_volume()}, link=True)}]
    results = analyzer().analysis_method(data, None)
    assert results["case-0001"]["duplicates"] == {"case-0002": 0}
    assert "error" in results["summary"]["references"]
    assert results["node_id"] == "node-1"


def test_failing_case_and_volume_are_reported(tmp_path, monkeypatch):
    import analysis

    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": synthetic_volume(), "b.nii.gz": padded_volume(),
                                                "c.nii.gz": synthetic_volume() * 2})}]
    load_case = analysis.load_case
    monkeypatch.setattr(analysis, "load_case", lambda case, **kw: 1 / 0 if case.case_id == "case-0003" else load_case(case, **kw))
    calculate_hash = analysis.calculate_hash
    monkeypatch.setattr(analysis, "calculate_hash", lambda image: calculate_hash(image) if image.shape[0] == 20 else [][0])
    results = analyzer().analysis_method(data, None)
    assert results["case-0001"]["duplicates"] == {}
    assert results["case-0002"] == {"basic_error": "Image could not be processed (IndexError)."}
    assert results["case-0003"] == {"basic_error": "Image could not be processed (ZeroDivisionError)."}


def test_file_names_only_on_request(tmp_path):
    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": synthetic_volume(), "b.nii.gz": padded_volume()}),
             "reference_images.tar": tar_bytes(tmp_path, {"c.nii.gz": synthetic_volume()})}]
    assert not any("source" in value for value in analyzer().analysis_method(data, None).values())
    results = analyzer(report_file_names=True).analysis_method(data, None)
    assert results["case-0001"]["source"] == "images.tar/a.nii.gz"
    assert results["case-0002"]["source"] == "images.tar/b.nii.gz"
    assert results["ref-0001"]["source"] == "reference_images.tar/c.nii.gz"
    assert "source" not in results["summary"]


def test_file_names_of_single_file_uploads(tmp_path):
    import SimpleITK as sitk

    sitk.WriteImage(sitk.GetImageFromArray(synthetic_volume()), str(tmp_path / "x.nii.gz"))
    data = [{"scans/x.nii.gz": (tmp_path / "x.nii.gz").read_bytes()}]
    results = analyzer(image_data=None, report_file_names=True).analysis_method(data, None)
    assert results["case-0001"]["source"] == "scans/x.nii.gz"


def test_unsupported_file_ending_stops_at_start():
    import types

    import pytest

    import analysis

    flame = types.SimpleNamespace(get_id=lambda: "node", get_role=lambda: "default", get_participant_ids=lambda: [])
    with pytest.raises(ValueError, match="Unsupported file endings"):
        analysis.MyAnalyzer(flame, None, "reference_images.tar", 100, ["nii.gz"])
