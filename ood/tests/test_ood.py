# SPDX-FileCopyrightText: Copyright 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
import io
import sys
import tarfile
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the analysis modules live in the parent folder
import analysis


def volume(seed):
    z, y, x = np.meshgrid(np.arange(20), np.arange(32), np.arange(32), indexing="ij")
    return (100 * np.sin(x / (3.0 + seed)) + 50 * np.cos(y / 4.0) + z).astype(np.float32)


def analyzer(**overrides):
    self = object.__new__(analysis.MyAnalyzer)  # a stub instead of a FLAME node
    self.flame = types.SimpleNamespace(get_id=lambda: "node-1", save_intermediate_data=lambda *args, **kwargs: None)
    self.image_data, self.file_endings, self.report_file_names = None, [".nii.gz"], False
    self.pretrained_model_path, self.n_max_normal, self.n_review_imgs, self.device_str = "unused", 200, 20, "cpu"
    self.staged = tempfile.mkdtemp()
    vars(self).update(overrides)
    return self


def nifti_bytes(tmp_path, array):
    sitk.WriteImage(sitk.GetImageFromArray(array), str(tmp_path / "volume.nii.gz"))
    return (tmp_path / "volume.nii.gz").read_bytes()


def tar_bytes(tmp_path, volumes, link=False):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, array in volumes.items():
            content = nifti_bytes(tmp_path, array)
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        if link:
            info = tarfile.TarInfo("link.nii.gz")
            info.type, info.linkname = tarfile.SYMTYPE, "a.nii.gz"
            tar.addfile(info)
    return buffer.getvalue()


def test_broken_archive_gives_a_result_with_the_error(tmp_path):
    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": volume(0)}, link=True)}]
    result = analyzer().analysis_method(data, None)
    assert "error" in result["summary"]
    assert result["ood_files"] == [] and result["scores_only"] == {}
    assert result["node_id"] == "node-1"


def test_failing_case_is_reported_and_no_valid_image_still_gives_a_result(tmp_path, monkeypatch):
    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": volume(0), "b.nii.gz": np.zeros((20, 32, 32), np.float32)})}]
    load_case = analysis.load_case
    monkeypatch.setattr(analysis, "load_case", lambda case, **kw: 1 / 0 if case.case_id == "case-0001" else load_case(case, **kw))
    result = analyzer().analysis_method(data, None)
    reasons = {entry["Name"]: entry["Information"] for entry in result["invalid_files"]}
    assert reasons == {"case-0001": "Image could not be processed (ZeroDivisionError).", "case-0002": "Unique values less than 20"}
    assert result["summary"]["n_cases"] == 2 and result["ood_files"] == []


def test_file_names_only_on_request(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis.MyAnalyzer, "find_abnormal_samples", lambda self, dataset: ({}, {}))
    data = [{"images.tar": tar_bytes(tmp_path, {"export/a.nii.gz": volume(0)}), "scans/b.nii.gz": nifti_bytes(tmp_path, volume(1))}]
    assert "sources" not in analyzer().analysis_method(data, None)
    result = analyzer(report_file_names=True).analysis_method(data, None)
    assert result["sources"] == {"case-0001": "images.tar/export/a.nii.gz", "case-0002": "scans/b.nii.gz"}


def test_unsupported_file_ending_stops_at_start():
    flame = types.SimpleNamespace(get_id=lambda: "node", get_role=lambda: "default", get_participant_ids=lambda: [])
    with pytest.raises(ValueError, match="Unsupported file endings"):
        analysis.MyAnalyzer(flame, None, "model.pth", 200, 20, ["nii.gz"], None)


MODEL = analysis.SPECTRE_WEIGHTS  # in the OOD master image


def ranking_data(tmp_path, n_normal=12):
    noise = np.random.default_rng(0).uniform(-500, 500, (20, 32, 32)).astype(np.float32)  # a very different histogram
    volumes = {f"n{i:02d}.nii.gz": volume(i) for i in range(n_normal)}
    return [{"images.tar": tar_bytes(tmp_path, {**volumes, "outlier.nii.gz": noise})}]


def test_ranking_end_to_end_is_reproducible(tmp_path):
    data = ranking_data(tmp_path)
    result = analyzer(pretrained_model_path=MODEL).analysis_method(data, None)
    # 13 images, budget 20: 6 abnormal places, 2 + 1 + 2 after rounding down
    names = [entry["Name"] for entry in result["ood_files"]]
    assert len(names) == 5 and len(set(names)) == 5
    assert "case-0013" in names  # the outlier (IDs follow the sorted paths)
    assert all(entry["Image"] == entry["Name"] for entry in result["ood_files"])
    assert len(result["scores_only"]) == 13 and all(float(s["s3"]) != 0 for s in result["scores_only"].values())
    assert not {"ranking_error", "ranking_skipped", "stage3_error"} & set(result["summary"])
    again = analyzer(pretrained_model_path=MODEL).analysis_method(ranking_data(tmp_path), None)
    assert again["ood_files"] == result["ood_files"] and again["scores_only"] == result["scores_only"]


def test_single_image_skips_the_ranking(tmp_path):
    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": volume(0)})}]
    result = analyzer(pretrained_model_path=MODEL).analysis_method(data, None)
    assert result["ood_files"] == [] and "ranking_skipped" in result["summary"]
    assert "ranking_error" not in result["summary"]


def test_failing_stage_3_keeps_stages_1_and_2(tmp_path, monkeypatch):
    def out_of_memory(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(analysis, "get_top_n_abnormal_patchcore", out_of_memory)
    result = analyzer(pretrained_model_path=MODEL).analysis_method(ranking_data(tmp_path), None)
    assert len(result["ood_files"]) == 3  # 2 from stage 1, 1 from stage 2
    assert result["summary"]["stage3_error"].startswith("Stage 3 skipped (RuntimeError)")
    assert "ranking_error" not in result["summary"]


def test_missing_spectre_weights_keep_stages_1_and_2(tmp_path):
    result = analyzer(pretrained_model_path="/does/not/exist.pt").analysis_method(ranking_data(tmp_path), None)
    assert len(result["ood_files"]) == 3
    assert result["summary"]["stage3_error"].startswith("Stage 3 skipped")
