# nnU-Net liver

<sub>Copyright German Cancer Research Center (DKFZ) and contributors. Please make sure that your usage of this code is in compliance with its [license](../LICENSE).</sub>

Liver and liver tumour segmentation of CT images on FLAME data nodes with the pretrained nnU-Net (v1) model
`Task029_LiTS`. Every node segments its own images. By default, only numbers leave the node: the liver and tumour
volume and the number of tumour lesions per case. The segmentations themselves stay in node-local storage and can
be returned on request, see [Segmentations in the result](#segmentations-in-the-result).

The segmentation is done by [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) with its pretrained v1 model for the
[LiTS](https://competitions.codalab.org/competitions/17094) challenge.

## How it works

1. **Input.** The analysis reads the node's S3 data store. Archives (`.tar`, also compressed) are unpacked; an
   archive with links or paths outside the archive is rejected. The input crawler is the same as in duplicates and
   OOD. It finds DICOM images by content and groups them by their (StudyInstanceUID, SeriesInstanceUID) tags, so
   the folder layout does not decide what a case is. Other files (e.g. DICOM SEG, scouts) are counted in
   `summary.skipped_files`. Only CT series with at least 3 slices are segmented, other series (e.g. MR) are listed
   in `invalid_files`. NIfTI files (`.nii`, `.nii.gz`) are only read with `--file_endings`. They are used as
   they are, so they must be CT volumes.
2. **IDs.** Cases get the IDs `case-0001`, `case-0002`, …; a series that MITK splits into several image stacks
   gets `case-0001_stack1`, … The mapping from case ID to its source (series UID or file path) is stored in
   node-local storage only (`save_intermediate_data(location="local", tag="input-mapping")`).
3. **Conversion.** Each DICOM series is converted to NIfTI with the MITK file converter of the master image.
4. **Segmentation.** `nnUNet_predict` (3d_fullres, `nnUNetTrainerV2`, `nnUNetPlansv2.1`) segments every case:
   label 1 liver, label 2 tumour.
5. **Result.** Per case: `liver_ml` (liver including tumour), `tumour_ml`, and `tumour_lesions` (separate tumour
   regions, 26-connected). DICOM cases also get a DICOM SEG that references their source series. Segmentations
   are saved in node-local storage (`tag="segmentations"`).

## Running it on the FLAME Hub

1. Select the nnU-Net liver master image (`python/use-cases/nnunet-liver` in PrivateAIM/master-images). It
   contains nnU-Net v1, the pretrained model and the MITK file converter.
2. Upload `analysis.py`, `input_crawler.py` and `conversion.py`, and choose `analysis.py` as the entrypoint.
3. Optional arguments, one entry per argument (`--flag=value`, or the flag and each value as separate entries):

| Argument | Default | Description |
|---|---|---|
| `--image_data` | all files | S3 key of the input images |
| `--folds` | all five | folds of the model ensemble, e.g. `0` |
| `--disable_tta` | off | skip test-time augmentation (about 8× faster) |
| `--file_endings` | `.dcm` | file types to read: `.dcm`, `.nii.gz`, `.nii`, e.g. `.dcm .nii.gz .nii` |
| `--return_segmentations` | off | also return the segmentations, see below |

Run it on nodes with a GPU. On a CPU, use `--folds=0` and `--disable_tta`: a CT then takes about
15–20 minutes; the full ensemble with test-time augmentation would take many hours per case.

### Segmentations in the result

> [!WARNING]
> With `--return_segmentations`, the segmentations **leave the node** and are visible to everyone who can see the
> result. They are image-derived data: a liver mask shows the shape of a patient's organ. Only use the option if
> every participating node has agreed.

Each case is returned once, as DICOM SEG. A DICOM SEG is built from the DICOM images it segments, so NIfTI
input cannot get one. These cases, and cases whose conversion failed, are returned as NIfTI instead.

The segmentations are returned as they are, without de-identification, so the DICOM SEG stays valid DICOM.
It keeps the patient and study attributes of its source images (e.g. PatientName, PatientID, StudyDate) and
points to their UIDs. **The input data must therefore be pseudonymised before the analysis.** This is the
responsibility of each node. Without the option, the result contains numbers only.

## Output

A pickle with a list of one dictionary per node:

```python
[
    {
        "statistics": {"case-0001": {"liver_ml": 1634.2, "tumour_ml": 12.5, "tumour_lesions": 2}, ...},
        "invalid_files": {"case-0004": {"reason": "Not a CT series"}},
        "summary": {"n_cases": 4, "n_prepared": 3, "n_invalid": 1, "skipped_files": {"localizer": 2},
                    "n_segmented": 3, "n_dicom_seg": 2},
        "node_id": "8f3c…",
        # only with --return_segmentations:
        "dicom_seg": {"case-0001": b"...", "case-0002": b"..."},
        "nifti_seg": {"case-0003": b"..."},
    },
]
```

| Field | Meaning |
|---|---|
| `statistics` | per case: liver volume (ml, incl. tumour), tumour volume (ml), number of tumour lesions |
| `invalid_files` | inputs or cases that could not be used, with a fixed reason (no paths) |
| `summary` | counts only. If the input cannot be read at all, no case could be prepared or the prediction failed, it also has an `error` |
| `node_id` | the FLAME ID of the node that sent this entry. The list is not ordered by node, so use this ID to tell the nodes apart |
| `dicom_seg` | only with `--return_segmentations`: the DICOM SEG per case |
| `nifti_seg` | only with `--return_segmentations`, and only if some cases have no DICOM SEG: their segmentation as NIfTI |

## Tests

```bash
cd nnunet-liver
pip install pytest  # not part of the master image
python -m pytest tests
```

The tests use synthetic data only and need the packages of the master image, so run them in that image.

## License and citation

The code in this folder is under the Apache License 2.0 of this repository. The master image contains
[nnU-Net v1](https://github.com/MIC-DKFZ/nnUNet/tree/nnunetv1) (Apache License 2.0), the
[MITK](https://www.mitk.org) file converter (BSD 3-Clause) and the pretrained `Task029_LiTS` model, which is
published under [CC BY-NC 4.0](https://zenodo.org/records/4003545) (non-commercial use only) and is subject to
the license of the LiTS training data. nnU-Net v1 depends on [MedPy](https://github.com/loli/medpy) (GPL-3.0); this
analysis does not import nnU-Net or MedPy but runs `nnUNet_predict` as a separate program.

If you use this analysis, please cite nnU-Net and the LiTS challenge:

```text
Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring
method for deep learning-based biomedical image segmentation. Nature Methods, 18(2), 203-211.

Bilic, P., Christ, P., Li, H. B., et al. (2023). The Liver Tumor Segmentation Benchmark (LiTS). Medical Image
Analysis, 84, 102680.
```
