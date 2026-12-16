# SPDX-FileCopyrightText: Copyright 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
"""DICOM <-> NIfTI conversion for the nnU-Net analysis: DICOM series to NIfTI with the MITK file converter, the
*.mitklabel.json that describes a prediction, and the prediction back to DICOM SEG."""
from pathlib import Path
from subprocess import PIPE, run
import json
import math
import os
import random
import shutil
import uuid

import numpy as np
import pydicom
import SimpleITK as sitk


def get_sorted_reference_files(dicom_files, preserve_order=False):
    """
    Puts one volume's slices in the order its frames appear in.

    Takes an explicit file list rather than a directory: the crawler already
    decided which files belong to this series, and a directory listing would
    silently pull in slices of a different series that happens to sit in the
    same folder.

    :param dicom_files: Paths of the slices of exactly one converted volume.
    :param preserve_order: Keep the given order instead of sorting by z.
        Set by callers that recovered the converted volume's own slice order
        and must not risk reordering its frames.
    :return: Tuple ``(reference_files, skipped)``. ``reference_files`` is a
        list of ``[index, absolute_path]``; ``skipped`` lists files that
        carry no usable ImagePositionPatient.
    """
    z_sorted = []
    skipped = []
    for order, file_path in enumerate(dicom_files):
        try:
            dataset = pydicom.dcmread(file_path, stop_before_pixels=True, force=True)
        except Exception as exc:
            skipped.append((os.path.abspath(file_path), f"unreadable DICOM: {exc}"))
            continue

        image_position = dataset.get("ImagePositionPatient", None)
        if image_position is None or len(image_position) != 3:
            skipped.append((os.path.abspath(file_path), "no ImagePositionPatient"))
            continue

        sort_key = order if preserve_order else float(image_position[2])
        z_sorted.append((sort_key, os.path.abspath(file_path)))

    z_sorted.sort(key=lambda entry: entry[0])
    reference_files = [[index, path] for index, (_, path) in enumerate(z_sorted)]
    return reference_files, skipped


def get_dicom_value(ds, tag):
    elem = ds.get(tag)
    return str(elem.value) if elem and elem.value is not None else ""


def create_mitklabel_json(file: str, dicom_files, output_json_path: str,
                          preserve_order=False):
    """
    Builds the ``*.mitklabel.json`` describing how a segmentation maps back
    onto its source slices, so MITK can write a valid DICOM SEG.

    :param file: Path the nnU-Net segmentation for this case will be written to.
    :param dicom_files: Paths of the slices of exactly one converted volume.
    :param preserve_order: Keep the given slice order instead of sorting by z.
    :param output_json_path: Path to write the JSON to.
    """
    reference_files, skipped = get_sorted_reference_files(dicom_files, preserve_order)

    if not reference_files:
        raise ValueError(
            f"No slice of this series carries a usable ImagePositionPatient "
            f"({len(dicom_files)} files inspected); cannot build a DICOM SEG reference."
        )
    if skipped:
        # A partial reference list would place the segmentation on the wrong
        # slices. Fail this case instead of emitting a geometrically invalid
        # SEG - the caller falls back to returning the NIfTI segmentation.
        raise ValueError(
            f"{len(skipped)} of {len(dicom_files)} slices lack a usable "
            f"ImagePositionPatient (first: {skipped[0][0]} - {skipped[0][1]}); "
            "the DICOM SEG reference would not match the converted volume."
        )

    zmax = len(reference_files) - 1

    # Reading the first DICOM for metadata
    ds = pydicom.dcmread(reference_files[0][1], stop_before_pixels=True, force=True)

    tags_to_extract = [
        "0008,0050", "0008,1030", "0010,0010", "0010,0020", "0010,0030",
        "0010,0040", "0012,0050", "0012,0060", "0012,0071", "0020,000D"
    ]

    # Extract TemporoSpatialStringProperty values
    temporo_spatial = {}
    for tag_str in tags_to_extract:
        group, element = (int(x, 16) for x in tag_str.split(","))
        tag_key = f"DICOM.{tag_str.replace(',', '.')}"
        value = get_dicom_value(ds, (group, element))
        temporo_spatial[tag_key] = {
            "values": [{
                "t": 0,
                "value": value,
                "z": 0,
                "zmax": zmax
            }]
        }

    temporo_spatial["DICOM.0008.0060"] = {     # hardcoded tags
        "values": [{
            "t": 0,
            "value": "SEG",
            "z": 0
        }]
    }
    temporo_spatial["DICOM.0008.103E"] = {    # hardcoded tags
        "values": [{
            "t": 0,
            "value": "nnUNet Segmentation",
            "z": 0
        }]
    }
    temporo_spatial["DICOM.0070.0084"] = {    # hardcoded tags
        "values": [{
            "t": 0,
            "value": "EUCAIM",
            "z": 0
        }]
    }

    data = {
        "groups": [
            {
                "_file": file
            }
        ],
        "properties": {
            "StringLookupTableProperty": {
                "referenceFiles": reference_files
            },
            "TemporoSpatialStringProperty": temporo_spatial
        },
        "type": "org.mitk.multilabel.segmentation.stack",
        "uid": str(uuid.uuid4()),
        "version": 3,
    }

    with open(output_json_path, 'w') as f:
        json.dump(data, f, indent=4)


def _label_values_in_nifti(nifti_path):
    """
    Reads the label values actually present in a segmentation.

    :param nifti_path: Path to a segmentation volume.
    :return: Sorted list of the non-zero voxel values.
    """
    nifti_image = sitk.ReadImage(nifti_path)
    data = sitk.GetArrayFromImage(nifti_image)
    unique_labels = np.unique(data)
    return sorted(int(value) for value in unique_labels if value != 0)


def update_mitk_json_labels_property(json_dict: dict, label_names=None):
    """
    Adds one label description per label value present in the segmentation.

    The values are taken from the segmentation itself rather than counted:
    a prediction containing only label 2 must stay label 2, not be renumbered
    to 1, or the DICOM SEG describes the wrong structure.

    :param json_dict: Parsed ``*.mitklabel.json`` content; mutated in place.
    :param label_names: Optional ``{label value: name}``. Other labels are named ``Label <value>``.
    :return: True if the segmentation contains any label, False if it is empty.
    """
    def random_color():
        return [random.random(), random.random(), random.random()]

    file = json_dict['groups'][0]['_file']
    label_values = _label_values_in_nifti(file)
    if not label_values:
        return False

    json_dict['groups'][0]['labels'] = [
        {
            "DICOM.0062.0002.0062.0008":
                {
                    "type": "TemporoSpatialStringProperty",
                    "value": {
                        "values": [
                            {
                                "t": 0,
                                "value": "AUTOMATIC",
                                "z": 0
                            }
                        ]
                    }
                },
            "color": random_color(),
            "locked": True,
            "name": (label_names or {}).get(label, f"Label {label}"),
            "opacity": 0.6,
            "tracking_id": str(label),
            "value": label,
            "visible": True
        }
        for label in label_values
    ]
    return True


execution_timeout = 1200


NIFTI_SUFFIX = ".nii.gz"


# How close a converted volume's slice plane must be to a source slice's
# ImagePositionPatient to be considered the same slice, in millimetres.
# Observed agreement is ~1e-6 mm, so this is loose by four orders of magnitude
# while staying far below any real slice spacing.
POSITION_TOLERANCE_MM = 0.01


# Default location of the MITK file converter; the environment variable MITK_FILE_CONVERTER overrides it.
DEFAULT_MITK_FILE_CONVERTER = "/app/mitk/apps/MitkFileConverter.sh"


def mitk_file_converter():
    """
    :return: Path of the MITK command line converter to invoke.
    """
    return os.environ.get("MITK_FILE_CONVERTER", DEFAULT_MITK_FILE_CONVERTER)


def run_mitk_converter(input_path, output_path):
    """
    Runs the MITK command line converter and fails loudly if it did not
    produce the requested output.

    :param input_path: Path handed to MITK's ``-i``.
    :param output_path: Path handed to MITK's ``-o``.
    """
    command = [mitk_file_converter(), "-i", str(input_path), "-o", str(output_path)]
    output = run(
        command,
        stdout=PIPE,
        stderr=PIPE,
        universal_newlines=True,
        timeout=execution_timeout,
    )

    if output.returncode != 0:
        raise RuntimeError(
            f"MitkFileConverter failed with exit code {output.returncode} for {input_path}"
        )
    if not Path(output_path).exists():
        raise RuntimeError(f"MitkFileConverter produced no output at {output_path}")


def slice_positions(dicom_files):
    """
    Reads the patient-space position of every slice of one series.

    :param dicom_files: Paths of the slices of exactly one series.
    :return: List of ``(x, y, z)`` tuples, or None where a slice carries no
        usable ImagePositionPatient, aligned with ``dicom_files``.
    """
    positions = []
    for file_path in dicom_files:
        try:
            dataset = pydicom.dcmread(file_path, stop_before_pixels=True, force=True)
            image_position = dataset.get("ImagePositionPatient", None)
        except Exception:
            image_position = None

        if image_position is None or len(image_position) != 3:
            positions.append(None)
        else:
            positions.append(tuple(float(value) for value in image_position))
    return positions


def match_stack_slices(stack_path, dicom_files, positions):
    """
    Recovers which source slices MITK put into one converted volume.

    MITK resolves a series into image stacks by rules of its own (slice
    equidistance, orientation, gantry tilt), and a series can yield more than
    one volume. Rather than reimplementing those rules - and risking a
    reference list that disagrees with what MITK actually wrote - this reads
    the answer back out of the converted volume: every frame's plane position
    is looked up among the source slices, so the reference list is derived
    from the volume itself.

    :param stack_path: One volume MITK produced.
    :param dicom_files: Paths of the slices of the whole series.
    :param positions: ``slice_positions(dicom_files)``.
    :return: The source slices making up this volume, in frame order.
    """
    image = sitk.ReadImage(str(stack_path))
    depth = image.GetSize()[2]

    matched = []
    for index in range(depth):
        target = image.TransformIndexToPhysicalPoint((0, 0, index))
        distances = sorted(
            (math.dist(target, position), order)
            for order, position in enumerate(positions)
            if position is not None
        )

        if not distances or distances[0][0] > POSITION_TOLERANCE_MM:
            raise ValueError(
                f"frame {index} of {Path(stack_path).name} matches no source slice"
            )
        if len(distances) > 1 and distances[1][0] <= POSITION_TOLERANCE_MM:
            raise ValueError(
                f"frame {index} of {Path(stack_path).name} matches several source slices"
            )
        matched.append(dicom_files[distances[0][1]])

    return matched


def convert_series(entry, staging_root, convert_output_dir, json_output_dir):
    """
    Converts one crawled DICOM series to NIfTI and writes the
    ``*.mitklabel.json`` needed to turn each prediction back into a DICOM SEG.

    The crawler has isolated the series in its own directory, because MITK
    resolves the series around the file it is given by scanning the containing
    folder: handed a folder holding several series it converts one of them and
    the rest are lost.

    MITK may still resolve one series into several image stacks (a scout with
    several orientations, an acquisition with a spacing gap). Each stack is
    kept as its own case, with a reference list recovered from that stack's
    own geometry, so every stack gets a DICOM SEG that matches it. Slices
    MITK left out of every stack are reported rather than assumed converted.

    :param entry: Dict with ``case_name``, the staged series directory ``path`` and the source ``files``.
    :param staging_root: Directory for the converted stacks.
    :param convert_output_dir: Directory for the converted NIfTI volumes.
    :param json_output_dir: Directory for the ``*.mitklabel.json`` files.
    :return: Dict with the list of ``cases`` (each with ``case_name``,
        ``nifti_path``, ``mitklabel_path`` and a ``warning`` if no DICOM SEG
        can be described for it) and the ``dropped_files`` MITK ignored.
    """
    case_name = entry["case_name"]
    series_dir = entry["path"]

    staged_files = sorted(Path(series_dir).iterdir())
    if not staged_files:
        raise RuntimeError(f"No DICOM files were staged for series {case_name}")

    # Convert into a private directory: MITK names any additional stack after
    # the requested output, so a shared directory would mix those extra
    # volumes, under names of MITK's choosing, into the other cases.
    stack_dir = Path(staging_root) / f"{case_name}_converted"
    shutil.rmtree(stack_dir, ignore_errors=True)
    stack_dir.mkdir(parents=True)

    run_mitk_converter(staged_files[0], stack_dir / (case_name + NIFTI_SUFFIX))

    stacks = sorted(stack_dir.iterdir())
    if not stacks:
        raise RuntimeError(f"MitkFileConverter produced no volume for series {case_name}")

    positions = slice_positions(entry["files"])
    resolved = []
    for stack in stacks:
        try:
            matched = match_stack_slices(stack, entry["files"], positions)
            warning = None
        except Exception as exc:
            matched = []
            warning = f"Cannot map {stack.name} back onto its source slices ({type(exc).__name__})"
        resolved.append({"stack": stack, "files": matched, "warning": warning})

    # Order the stacks by the first source slice each one contains, so the
    # case names do not depend on the names MITK happened to write.
    slice_order = {path: index for index, path in enumerate(entry["files"])}
    resolved.sort(
        key=lambda item: (
            min((slice_order[path] for path in item["files"]), default=len(slice_order)),
            item["stack"].name,
        )
    )

    multi_stack = len(resolved) > 1
    cases = []
    used_files = set()
    for number, item in enumerate(resolved, start=1):
        name = f"{case_name}_stack{number}" if multi_stack else case_name

        nifti_path = Path(convert_output_dir) / (name + NIFTI_SUFFIX)
        # Never reuse a file left behind by an earlier round in the same container.
        if nifti_path.exists():
            nifti_path.unlink()
        shutil.move(str(item["stack"]), str(nifti_path))
        used_files.update(item["files"])

        warning = item["warning"]
        json_filepath = Path(json_output_dir) / (name + ".mitklabel.json")
        if warning:
            json_filepath = None
        else:
            seg_out_filename = Path(json_output_dir) / (name + NIFTI_SUFFIX)
            try:
                create_mitklabel_json(
                    str(seg_out_filename), item["files"], str(json_filepath),
                    preserve_order=True,
                )
            except Exception as exc:
                # Without valid metadata this case cannot become a DICOM SEG,
                # but the prediction itself is still useful and is returned
                # as NIfTI.
                if json_filepath.exists():
                    json_filepath.unlink()
                json_filepath = None
                warning = f"No DICOM SEG metadata for {name} ({type(exc).__name__})"

        if warning:
            print(warning)
        cases.append({
            "case_name": name,
            "nifti_path": nifti_path,
            "mitklabel_path": json_filepath,
            "warning": warning,
        })

    shutil.rmtree(stack_dir, ignore_errors=True)

    return {
        "cases": cases,
        "dropped_files": [path for path in entry["files"] if path not in used_files],
    }


DCMSEG_SUFFIX = ".dcm"


def convert_to_dcmseg(json_file_path: Path, output_dir=None, label_names=None):
    """
    Turns one nnU-Net prediction into a DICOM SEG using the metadata its
    ``*.mitklabel.json`` carries.

    :param json_file_path: Path to the case's ``*.mitklabel.json``.
    :param output_dir: Directory to write the DICOM SEG to. Defaults to the
        parent of the prediction directory, as ``start_nnunet.sh`` expects.
    :param label_names: Optional ``{label value: name}`` for the segments.
    :return: Path to the written DICOM SEG, or None if the prediction is
        empty and there is nothing to describe.
    """
    json_file_path = Path(json_file_path)
    with open(json_file_path, 'r') as f:
        json_dict = json.load(f)
    file = Path(json_dict['groups'][0]['_file'])
    file_id = Path(file.stem).stem

    # add labels info into the json dict
    if not update_mitk_json_labels_property(json_dict, label_names):
        print('###########################')
        print('No segmentations were produced, skipping:', file_id)
        print('###########################')
        return None

    # write back with label info
    with open(json_file_path, 'w') as handle:
        json.dump(json_dict, handle, indent=4)

    if output_dir is None:
        output_dir = json_file_path.parent.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dcm_output_filepath = output_dir / (file_id + DCMSEG_SUFFIX)
    # Never reuse a file left behind by an earlier round in the same container.
    if dcm_output_filepath.exists():
        dcm_output_filepath.unlink()

    run_mitk_converter(json_file_path, dcm_output_filepath)

    return dcm_output_filepath
