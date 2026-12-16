# SPDX-FileCopyrightText: Copyright 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
import argparse
import gzip
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy import ndimage
import SimpleITK as sitk

import conversion
from input_crawler import crawl_payload

from flame.star import StarAnalyzer, StarAggregator, StarModel

TASK_NAME = "Task029_LiTS"
# the pretrained model in the master image; its folder is named Task029_LITS by the download
MODEL_ROOT = Path(os.environ.get("RESULTS_FOLDER", "/nnUNet_results_folder")) / "nnUNet" / "3d_fullres"
LIVER, TUMOUR = 1, 2  # labels of Task029_LiTS
LABEL_NAMES = {LIVER: "Liver", TUMOUR: "Tumour"}
FILE_ENDINGS = (".dcm", ".nii.gz", ".nii")
MIN_SLICES = 3

def segmentation_statistics(path):
    """Liver volume (liver incl. tumour), tumour volume (ml) and the number of separate tumour lesions."""
    image = sitk.ReadImage(str(path))
    labels = sitk.GetArrayFromImage(image)
    voxel_ml = float(np.prod(image.GetSpacing())) / 1000.0
    tumour = labels == TUMOUR
    _, lesions = ndimage.label(tumour, structure=np.ones((3, 3, 3)))
    return {
        "liver_ml": round(float(np.isin(labels, (LIVER, TUMOUR)).sum()) * voxel_ml, 1),
        "tumour_ml": round(float(tumour.sum()) * voxel_ml, 1),
        "tumour_lesions": int(lesions),
    }


class nnUNetAnalyzer(StarAnalyzer):
    def __init__(self, flame, folds=None, disable_tta=False, return_segmentations=False, file_endings=None):
        """
        Initializes the nnUNet Analyzer node.

        :param flame: Instance of FlameCoreSDK to interact with the FLAME components.
        :param folds: Folds to use (default: all); e.g. ["0"] on CPU-only nodes.
        :param disable_tta: Skip test-time augmentation (about 8x faster).
        :param return_segmentations: Also return the segmentations (DICOM SEG, NIfTI where there is none). By
            default they stay in node-local storage and only statistics are returned.
        :param file_endings: File types to read (default: DICOM only), a subset of ``FILE_ENDINGS``.
        """
        unsupported = sorted(set(file_endings or ()) - set(FILE_ENDINGS))
        if unsupported:
            raise ValueError(f"Unsupported file endings: {unsupported}")
        super().__init__(flame)

        self.folds = folds
        self.disable_tta = disable_tta
        self.return_segmentations = return_segmentations
        self.file_endings = file_endings

        print("Init of nnUNet analyzer finished ...")


    def stage_volume(self, source_path, data_dir, case_name):
        """
        Copies one NIfTI volume into the nnUNet input directory, gzipping a plain ``.nii`` on the way.

        :return: Path of the staged volume.
        """
        target_path = Path(data_dir) / f"{case_name}_0000.nii.gz"

        if str(source_path).lower().endswith(".gz"):
            shutil.copy(source_path, target_path)
            return target_path

        with open(source_path, "rb") as source, gzip.open(target_path, "wb") as target:
            shutil.copyfileobj(source, target)
        return target_path


    def prepare_nnunet_input(self, crawl, data_dir, seg_dir, staging_root):
        """
        Prepares one nnUNet input volume per crawled case: each CT series is converted on its own, NIfTI volumes
        are staged as they are.

        :return: Tuple ``(cases, invalid_files)``; ``cases`` maps a case name to its metadata, ``invalid_files``
            maps an input to why it was not usable.
        """
        invalid_files = {case_id: {"reason": reason} for case_id, reason in crawl.invalid_reasons().items()}
        series_count = sum(1 for case in crawl.cases if case.kind == "dicom")
        print(f"Found {series_count} DICOM series and {len(crawl.cases) - series_count} NIfTI volumes; "
              f"{len(invalid_files)} unusable inputs.")

        cases = {}
        for case in crawl.cases:
            case_name = case.case_id
            if case.kind == "dicom" and case.modality != "CT":
                invalid_files[case_name] = {"reason": "Not a CT series"}
                continue
            if case.kind == "dicom" and len(case.files) < MIN_SLICES:
                invalid_files[case_name] = {"reason": f"Series has fewer than {MIN_SLICES} slices"}
                continue
            try:
                if case.kind == "volume":
                    self.stage_volume(case.path, data_dir, case_name)
                    cases[case_name] = {"mitklabel_path": None}
                    continue

                print(f"Converting DICOM series {case_name} ({len(case.files)} slices)")
                entry = {"case_name": case_name, "path": case.path, "files": sorted(case.files)}
                result = conversion.convert_series(entry, staging_root, data_dir, seg_dir)
                if len(result["cases"]) > 1:
                    print(f"  MITK resolved this series into {len(result['cases'])} image stacks; "
                          "each one is segmented as its own case.")
                for case in result["cases"]:
                    cases[case["case_name"]] = {"mitklabel_path": case["mitklabel_path"]}
                    if case["warning"]:
                        invalid_files[case["case_name"]] = {
                            "reason": "No DICOM SEG can be described for this case; NIfTI only.",
                        }
                if result["dropped_files"]:
                    invalid_files[f"{case_name}-unused"] = {
                        "reason": f"MITK left {len(result['dropped_files'])} slice(s) out of every volume it produced",
                    }
            except Exception as exc:
                invalid_files[case_name] = {"reason": "Could not prepare input"}
                print(f"Skipping {case_name}: {type(exc).__name__}")

        # nnU-Net expects <case>_0000.nii.gz for the single input modality
        for f in sorted(Path(data_dir).glob("*.nii.gz")):
            if not f.name.endswith("_0000.nii.gz"):
                f.rename(f.with_name(f.name[:-7] + "_0000.nii.gz"))

        return cases, invalid_files


    def predict_command(self, data_dir, seg_dir):
        """
        Builds the nnUNet inference command.

        :param data_dir: Directory holding the prepared ``*_0000.nii.gz`` inputs.
        :param seg_dir: Directory the predictions are written to.
        :return: The command as a list of arguments.
        """
        return [
            "nnUNet_predict",
            "-i", str(data_dir),
            "-o", str(seg_dir),
            "-t", TASK_NAME,
            "-tr", "nnUNetTrainerV2",
            "-p", "nnUNetPlansv2.1",
            "-m", "3d_fullres",
        ] + (["-f", *self.folds] if self.folds else []) + (["--disable_tta"] if self.disable_tta else [])


    def run_prediction(self, data_dir, seg_dir, work_dir):
        """
        Runs nnUNet inference over every prepared case.

        The model folder in the image is named Task029_LITS, but nnUNet looks for Task029_LiTS. Instead of
        renaming it in the image (not allowed for a non-root analysis), a results folder in the work directory
        links to it under the expected name.
        """
        results = Path(work_dir) / "results" / "nnUNet" / "3d_fullres"
        results.mkdir(parents=True)
        model = next((MODEL_ROOT / name for name in (TASK_NAME, "Task029_LITS") if (MODEL_ROOT / name).is_dir()), None)
        if model is None:
            raise RuntimeError("The pretrained model is not in the master image.")
        (results / TASK_NAME).symlink_to(model, target_is_directory=True)
        env = {**os.environ, "RESULTS_FOLDER": str(Path(work_dir) / "results")}

        print("Running nnUNet prediction...")
        result = subprocess.run(self.predict_command(data_dir, seg_dir), env=env)
        if result.returncode != 0:
            raise RuntimeError(f"nnUNet prediction failed with exit code {result.returncode}")


    def collect_results(self, seg_dir, dcmseg_dir, cases, invalid_files):
        """
        Statistics per case, and the segmentations: DICOM SEG where the source metadata allows it, NIfTI for all.

        :return: Tuple ``(statistics, dicom_seg, nifti_seg)``; the last two map a case name to file bytes.
        """
        statistics, dicom_seg, nifti_seg = {}, {}, {}
        for case_name in sorted(cases):
            nifti_path = Path(seg_dir) / f"{case_name}.nii.gz"
            if not nifti_path.exists():
                invalid_files[case_name] = {"reason": "nnU-Net produced no segmentation."}
                continue
            statistics[case_name] = segmentation_statistics(nifti_path)
            nifti_seg[case_name] = nifti_path.read_bytes()

            mitklabel = Path(seg_dir) / f"{case_name}.mitklabel.json"
            if not mitklabel.exists():
                continue
            try:
                dcm_path = conversion.convert_to_dcmseg(mitklabel, output_dir=dcmseg_dir, label_names=LABEL_NAMES)
            except Exception as exc:
                invalid_files[case_name] = {"reason": "DICOM SEG conversion failed; NIfTI only."}
                print(f"DICOM SEG conversion failed for {case_name}: {type(exc).__name__}")
                continue
            if dcm_path and dcm_path.exists():
                dicom_seg[case_name] = dcm_path.read_bytes()
        return statistics, dicom_seg, nifti_seg


    def analysis_method(self, data, aggregator_results):
        """
        Segments the liver and liver tumours in every CT image of the node.

        :param data: List of input entries from FLAME (dict {filename: bytes} or raw bytes)
        :param aggregator_results: Previous aggregator results (unused)
        :return: dict with
                 - 'statistics': {case: {'liver_ml', 'tumour_ml', 'tumour_lesions'}}
                 - 'invalid_files': {case or file: {'reason': fixed message}}
                 - 'summary': counts only
                 - with --return_segmentations also 'dicom_seg': {case: bytes}, and 'nifti_seg' for cases without DICOM SEG
        """
        work = Path(tempfile.mkdtemp(prefix="flame_nnunet_"))
        try:
            data_dir, seg_dir = work / "data", work / "predictions"
            staging_root, dcmseg_dir = work / "dicom_series", work / "dcmseg"
            for directory in (data_dir, seg_dir):
                directory.mkdir()

            try:
                crawl = crawl_payload(data, file_endings=self.file_endings, workdir=work)
            except Exception as error:  # e.g. an archive with links; no str(error), messages can contain paths
                return {"statistics": {}, "invalid_files": {},
                        "summary": {"error": f"Input could not be read ({type(error).__name__})."},
                        "node_id": self.flame.get_id()}
            cases, invalid_files = self.prepare_nnunet_input(crawl, data_dir, seg_dir, staging_root)
            self.flame.save_intermediate_data(crawl.local_mapping(), location="local", tag="input-mapping")
            summary = {"n_cases": len(crawl.cases), "n_prepared": len(cases), "n_invalid": len(invalid_files),
                       "skipped_files": dict(sorted(crawl.skipped.items()))}

            if not cases:
                return {"statistics": {}, "invalid_files": invalid_files,
                        "summary": {**summary, "error": "No usable input could be prepared."},
                        "node_id": self.flame.get_id()}

            try:
                self.run_prediction(data_dir, seg_dir, work)
            except Exception as error:
                return {"statistics": {}, "invalid_files": invalid_files,
                        "summary": {**summary, "error": f"Prediction failed ({type(error).__name__})."},
                        "node_id": self.flame.get_id()}
            statistics, dicom_seg, nifti_seg = self.collect_results(seg_dir, dcmseg_dir, cases, invalid_files)
            summary = {**summary, "n_segmented": len(statistics), "n_dicom_seg": len(dicom_seg)}

            # the segmentations always stay on the node
            self.flame.save_intermediate_data({"dicom_seg": dicom_seg, "nifti_seg": nifti_seg},
                                              location="local", tag="segmentations")
            result = {"statistics": statistics, "invalid_files": invalid_files, "summary": summary,
                      "node_id": self.flame.get_id()}  # the result list is not ordered by node
            if self.return_segmentations:  # opt-in: image-derived data leaves the node
                result["dicom_seg"] = dicom_seg
                nifti_only = {name: content for name, content in nifti_seg.items() if name not in dicom_seg}
                if nifti_only:
                    result["nifti_seg"] = nifti_only
            print("nnUNet pipeline completed successfully.")
            return result
        finally:
            shutil.rmtree(work, ignore_errors=True)


class MyAggregator(StarAggregator):
    def __init__(self, flame):
        """
        Initializes the custom Aggregator node.

        :param flame: Instance of FlameCoreSDK to interact with the FLAME components.
        """
        super().__init__(flame)

        print("Init of aggregator finished ...")


    def aggregation_method(self, analysis_results):
        """
        Aggregates the analysis results from multiple analyzers into one dictionary.

        :return: analysis_results (dict): A single dictionary combining all individual results.
        """
        return analysis_results


    def has_converged(self, result, last_result, num_iterations=None):
        """
        Checks whether the analysis has converged if 'simple_analysis' in 'StarModel' is set to False.
        Always returns True, since only one iteration round is performed.

        :return (bool): True, indicating convergence after a single round.
        """
        return True


def main():
    """
    Entry point to initialize and run the StarModel pipeline with nnUNetAnalyzer.
    Parses console arguments and passes them to the analyzer.
    """
    parser = argparse.ArgumentParser(description="Run StarModel pipeline with custom analyzer parameters.")
    parser.add_argument("--image_data", type=str, default=None, help="S3 key of the input images (default: all files)")
    parser.add_argument("--folds", nargs="+", default=None, help="Folds to use (default: all), e.g. 0 on CPU-only nodes")
    parser.add_argument("--disable_tta", action="store_true", help="Skip test-time augmentation")
    parser.add_argument("--file_endings", nargs="+", default=None,
                        help="File types to read (default: .dcm), e.g. .dcm .nii.gz .nii")
    parser.add_argument("--return_segmentations", action="store_true",
                        help="Also return the segmentations (image-derived data leaves the node!)")

    argv = sys.argv[1:]
    if len(argv) == 1 and " " in argv[0]:
        argv = shlex.split(argv[0])
    args, unknown = parser.parse_known_args(argv)

    StarModel(
        analyzer=nnUNetAnalyzer,
        aggregator=MyAggregator,
        data_type="s3",
        query=[args.image_data] if args.image_data else None,
        simple_analysis=True,
        output_type="pickle",
        analyzer_kwargs={"folds": args.folds, "disable_tta": args.disable_tta,
                         "return_segmentations": args.return_segmentations, "file_endings": args.file_endings},
    )


if __name__ == "__main__":
    main()
