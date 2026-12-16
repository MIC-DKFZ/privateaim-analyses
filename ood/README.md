# OOD

<sub>Copyright German Cancer Research Center (DKFZ) and contributors. Please make sure that your usage of this code is in compliance with its [license](../LICENSE).</sub>

Out-of-distribution (anomaly) detection in 3D medical images on FLAME data nodes. Every node ranks its own
images by how unusual they are and returns a short list of candidates for a visual review, for example
images with artefacts, a wrong body region or a wrong modality. Images never leave the node. By default, the
result contains only opaque IDs, scores and fixed messages, no file names, paths, UIDs or patient attributes.

The OOD pipeline was developed by David Zimmerer (DKFZ, Division of Medical Image Computing). It builds on
[PatchCore3D](https://github.com/DFrolova/PatchCore3D) and [SPECTRE](https://github.com/cclaess/SPECTRE).

## How it works

1. **Input.** The analysis reads the node's S3 data store. DICOM files are found by content (with or without
   `.dcm`), grouped into series and split into single 3D volumes. NIfTI and NRRD are read only when listed in
   `--file_endings`. All images of one run should have the same modality. DICOM is loaded in a separate
   process, so the analysis keeps answering the node's health check during long loads.
2. **IDs.** Images get the IDs `case-0001`, `case-0002`, …; a series with several volumes gets `case-0001-1`,
   `case-0001-2`, … in file order. The mapping from case ID to its source (path in the archive, series UID) is
   stored in node-local storage only (`save_intermediate_data(location="local", tag="input-mapping")`), where
   later analyses of the same project can read it. The IDs follow the sorted paths, so the same data always
   gets the same IDs.
3. **Checks.** Volumes with fewer than 3 slices, and images that cannot be loaded, contain NaN or infinite
   values, have fewer than 20 distinct values (e.g. segmentations) or only 3 voxels or fewer along an axis are
   listed as invalid.
4. **Stage 1, image statistics.** Intensity and texture statistics of every image are scored with four outlier
   detectors (local outlier factor, isolation forest, one-class SVM, z-score) after standardising each
   statistic. The most normal images become the reference set for the next stages (`--n_max_normal`, at most
   half of the images).
5. **Stage 2, histograms.** Each image's 64-bin intensity histogram is compared with those of the reference set
   (Mahalanobis distance with a Ledoit-Wolf shrinkage covariance).
6. **Stage 3, PatchCore3D.** Features of a pretrained 3D network are compared with a memory bank built from the
   reference set, using the CT foundation model [SPECTRE](https://github.com/cclaess/SPECTRE) (each volume
   resized to 128³, single 1080-dimensional tokens). If stage 3 fails (e.g. no SPECTRE weights in the master
   image, no reference image large enough, or out of GPU memory), the review list keeps the images of stages 1
   and 2, and the summary says so (`stage3_error`).
7. **Review list.** Half of `--n_review_imgs` is filled with the most abnormal images, 37.5 % from stage 1,
   25 % from stage 2 and 37.5 % from stage 3 (at most 20 %, 10 % and 20 % of all images), each rounded down:
   with the default of 20, the list holds 3 + 2 + 3 = 8 images.
   With fewer than 6 valid images (or `--n_review_imgs` below 6) the list would stay empty, so no ranking is
   done (`ranking_skipped` in the summary). If stage 1 or 2 fails, the result still contains the invalid images
   and the summary, with a `ranking_error`; scores of the stages that finished before the error are kept.

## Running it on the FLAME Hub

1. Select the OOD master image (`python/use-cases/ood` in PrivateAIM/master-images). It contains PatchCore3D
   and the pretrained model.
2. Upload `analysis.py`, `input_crawler.py`, `stage1.py`, `stage2.py` and `stage3.py`, and choose `analysis.py`
   as the entrypoint.
3. Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--image_data` | all files | S3 key of the input images |
| `--file_endings` | `.dcm` | file types to read, e.g. `.dcm .nii.gz .nii .nrrd` |
| `--n_review_imgs` | `20` | size of the review budget; half of it is used for abnormal images |
| `--n_max_normal` | `200` | maximum size of the reference set |
| `--device_str` | GPU if available | torch device, e.g. `cpu`, `cuda` or `cuda:0` |
| `--pretrained_model_path` | weights in the master image | weights of the SPECTRE backbone used in stage 3 |
| `--query_keys` | | S3 keys to request; by default `--image_data` or all keys |
| `--report_file_names` | off | add the path inside the archive of each image to the result, see below |

Example: `--file_endings .dcm .nii.gz --n_review_imgs 40 --device_str cpu`

Tar archives (also compressed) are unpacked; nested folders and several series per archive are fine.

### File names in the result

> [!WARNING]
> With `--report_file_names`, the path of every image inside its archive **leaves the node** and is visible
> to everyone who can see the result, e.g. `"sources": {"case-0001": "images.tar/export_001/series_a"}`. In
> medical data, folder and file names often contain patient names, patient IDs, dates or DICOM UIDs.
> **Only use it if every participating node has agreed and has checked that its folder and file names contain
> no personal or identifying information.** Rename the data before the upload otherwise. Without the
> option, the result contains opaque IDs only.

## Output

A pickle with a list of one dictionary per node:

```python
[
    {
        "ood_files": [{"Name": "case-0013", "Image": "case-0013"}, ...],
        "invalid_files": [{"Name": "case-0001", "Image": "case-0001", "Information": "Unique values less than 20"}],
        "internal_information": [
            {"Name": "case-0013", "Image": "case-0013", "Information": "Anomaly detected",
             "AnomalyScores": {"s1": "0.999", "s2": "9617367.27", "s3": "103.84"}},
            {"Name": "case-0001", "Image": "case-0001", "Information": "Unique values less than 20",
             "Information2": "Invalid file"},
        ],
        "scores_only": {"case-0013": {"s1": "0.999", "s2": "9617367.27", "s3": "103.84"}, ...},
        "summary": {"n_cases": 13, "n_dicom_series": 0, "n_volume_files": 13, "n_invalid": 0, "skipped_files": {}},
        "node_id": "8f3c…",
    },
]
```

| Field | Meaning |
|---|---|
| `ood_files` | the review list: most abnormal images first per stage |
| `invalid_files` | images that could not be used, with the reason |
| `internal_information` | review list and invalid images together, with the scores of the review list |
| `scores_only` | scores of every valid image: `s1`, `s2`, `s3` for the three stages (higher is more abnormal; `0` if an image was not scored in a stage) |
| `summary` | counts of the input, no IDs; `skipped_files` counts files that were not used, by reason. `"duplicate instance"` counts DICOM files whose SOPInstanceUID already occurred. If the input cannot be read at all (e.g. an archive with links), it only has an `error`. A fixed message is added if the ranking was skipped (`ranking_skipped`), failed (`ranking_error`) or ran without stage 3 (`stage3_error`) |
| `sources` | only with `--report_file_names`: `{image ID: S3 key and path inside the archive}` |
| `node_id` | the FLAME ID of the node that sent this entry. The list is not ordered by node, so use this ID to tell the nodes apart |

`Image` is the image ID as well: the node-internal NIfTI copies are deleted after the run. The node-local input
mapping (see "How it works") leads from the ID to the original file.

## Tests

```bash
cd ood
pip install pytest  # not part of the master image
python -m pytest tests
```

The tests use synthetic volumes only and need the packages and the SPECTRE weights of the master image, so run
them in that image.

## License and citation

The code in this folder is under the Apache License 2.0 of this repository, except the histogram functions
in `stage2.py` and parts of `stage3.py`, which are adapted from [PatchCore3D](https://github.com/DFrolova/PatchCore3D) (commit
184a68b) under the MIT License below. The SPECTRE weights are not part of this repository; the master image
contains them. SPECTRE's code is under the MIT License, its weights under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use only, see the
[SPECTRE repository](https://github.com/cclaess/SPECTRE)).

```text
MIT License

Copyright (c) 2025 DFrolova

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

If you use this analysis, please cite PatchCore3D and SPECTRE:

```text
Frolova, D., Katrutsa, A., & Oseledets, I. (2023). Feature-Based Pipeline for Improving Unsupervised Anomaly
Segmentation on Medical Images. In International Workshop on Uncertainty for Safe Utilization of Machine
Learning in Medical Imaging (pp. 115-125). Springer.

Claessens, C., et al. (2025). Scaling Self-Supervised and Cross-Modal Pretraining for Volumetric CT
Transformers. arXiv:2511.17209.
```
