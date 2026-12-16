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
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, MRImageStorage, SegmentationStorage, generate_uid
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the analysis modules live in the parent folder
import analysis
from input_crawler import InputCrawler


def labels(tmp_path):
    array = np.zeros((20, 40, 40), dtype=np.uint8)
    array[2:18, 5:35, 5:35] = analysis.LIVER
    array[4:8, 10:14, 10:14] = analysis.TUMOUR   # lesion 1: 64 voxels
    array[10:12, 20:25, 20:25] = analysis.TUMOUR  # lesion 2: 50 voxels
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((2.0, 2.0, 2.5))  # 10 mm^3 per voxel
    image.SetOrigin((1.0, 2.0, 3.0))
    path = tmp_path / "case-0001.nii.gz"
    sitk.WriteImage(image, str(path))
    return path, array


def test_segmentation_statistics(tmp_path):
    path, array = labels(tmp_path)
    stats = analysis.segmentation_statistics(path)
    assert stats == {"liver_ml": round(16 * 30 * 30 * 10 / 1000, 1), "tumour_ml": round(114 * 10 / 1000, 1), "tumour_lesions": 2}


def analyzer(**overrides):
    self = object.__new__(analysis.nnUNetAnalyzer)  # a stub instead of a FLAME node
    self.flame = types.SimpleNamespace(get_id=lambda: "node-1", save_intermediate_data=lambda *args, **kwargs: None)
    self.folds, self.disable_tta, self.return_segmentations, self.file_endings = ["0"], True, False, None
    vars(self).update(overrides)
    return self


def test_broken_archive_gives_a_result_with_the_error():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        info = tarfile.TarInfo("link.nii.gz"); info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tar.addfile(info)
    result = analyzer().analysis_method([{"images.tar": buffer.getvalue()}], None)
    assert result["statistics"] == {} and "error" in result["summary"]
    assert result["node_id"] == "node-1"


def test_no_usable_input_gives_a_result_with_the_error():
    result = analyzer().analysis_method([{"notes.txt": b"no image"}], None)
    assert result["statistics"] == {} and result["summary"]["error"] == "No usable input could be prepared."
    assert result["node_id"] == "node-1"


def returned_segmentations(monkeypatch, cases, dicom_cases):
    self = analyzer(return_segmentations=True)
    monkeypatch.setattr(self, "prepare_nnunet_input", lambda *a: (cases, {}))
    monkeypatch.setattr(self, "run_prediction", lambda *a: None)
    monkeypatch.setattr(self, "collect_results", lambda *a: (
        {case: {} for case in cases}, dict.fromkeys(dicom_cases, b"dicom"), dict.fromkeys(cases, b"nifti")))
    return self.analysis_method([{"notes.txt": b"x"}], None)


def test_each_case_is_returned_once_dicom_seg_before_nifti(monkeypatch):
    result = returned_segmentations(monkeypatch, ["case-0001", "case-0002"], ["case-0001"])
    assert result["dicom_seg"] == {"case-0001": b"dicom"} and result["nifti_seg"] == {"case-0002": b"nifti"}


def test_only_dicom_seg_when_every_case_has_one(monkeypatch):
    result = returned_segmentations(monkeypatch, ["case-0001"], ["case-0001"])
    assert result["dicom_seg"] == {"case-0001": b"dicom"} and "nifti_seg" not in result


def test_work_directory_is_removed(monkeypatch):
    created = []
    real = tempfile.mkdtemp
    monkeypatch.setattr(analysis.tempfile, "mkdtemp", lambda **kw: created.append(real(**kw)) or created[-1])
    analyzer().analysis_method([{"notes.txt": b"no image"}], None)
    assert created and not Path(created[0]).exists()


def write_series(folder, n_slices, sop_class=CTImageStorage, modality="CT", image_type=("ORIGINAL", "PRIMARY", "AXIAL")):
    series_uid = generate_uid()
    folder.mkdir()
    for index in range(n_slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = sop_class, generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID = "1.2.3", series_uid
        ds.Modality, ds.ImageType = modality, list(image_type)
        ds.save_as(str(folder / f"{index}.dcm"), enforce_file_format=True)
    return series_uid


def test_only_ct_series_with_enough_slices_are_converted(tmp_path, monkeypatch):
    root = tmp_path / "input"
    root.mkdir()
    write_series(root / "ct", 3)
    write_series(root / "mr", 3, sop_class=MRImageStorage, modality="MR")
    write_series(root / "seg", 1, sop_class=SegmentationStorage, modality="SEG")
    write_series(root / "scout", 3, image_type=("ORIGINAL", "PRIMARY", "LOCALIZER"))
    write_series(root / "short", 2)
    crawl = InputCrawler.from_file_endings(analysis.FILE_ENDINGS).crawl(root)
    converted = []
    monkeypatch.setattr(analysis.conversion, "convert_series", lambda entry, *a: converted.append(len(entry["files"])) or {
        "cases": [{"case_name": entry["case_name"], "mitklabel_path": None, "warning": None}], "dropped_files": []})
    cases, invalid_files = analyzer().prepare_nnunet_input(crawl, tmp_path, tmp_path, tmp_path)
    assert converted == [3] and len(cases) == 1
    assert sorted(entry["reason"] for entry in invalid_files.values()) == [
        "Not a CT series", "Series has fewer than 3 slices"]
    assert crawl.skipped == {"non-image object": 1, "localizer": 3}


def test_failed_prediction_gives_a_result_with_the_error(monkeypatch):
    def fail(*args):
        raise RuntimeError("nnUNet prediction failed with exit code 1")
    self = analyzer()
    monkeypatch.setattr(self, "prepare_nnunet_input", lambda *a: ({"case-0001": {}}, {}))
    monkeypatch.setattr(self, "run_prediction", fail)
    result = self.analysis_method([{"notes.txt": b"x"}], None)
    assert result["statistics"] == {} and result["summary"]["error"] == "Prediction failed (RuntimeError)."
    assert result["node_id"] == "node-1"


def test_nifti_is_read_only_with_file_endings(monkeypatch):
    crawls = []
    for endings in (None, [".dcm", ".nii.gz"]):
        self = analyzer(file_endings=endings)
        monkeypatch.setattr(self, "prepare_nnunet_input", lambda crawl, *a: crawls.append(crawl) or ({}, {}))
        self.analysis_method([{"scan.nii.gz": b"x"}], None)
    assert [len(crawl.cases) for crawl in crawls] == [0, 1]


def test_nrrd_is_rejected():
    with pytest.raises(ValueError, match="nrrd"):
        analysis.nnUNetAnalyzer(None, file_endings=[".dcm", ".nrrd"])


def test_dicom_seg_segments_are_named(tmp_path):
    path, _ = labels(tmp_path)
    json_dict = {"groups": [{"_file": str(path)}]}
    assert analysis.conversion.update_mitk_json_labels_property(json_dict, analysis.LABEL_NAMES)
    assert [label["name"] for label in json_dict["groups"][0]["labels"]] == ["Liver", "Tumour"]
