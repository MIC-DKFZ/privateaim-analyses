# Duplicates

<sub>Copyright German Cancer Research Center (DKFZ) and contributors. Please make sure that your usage of this code is in compliance with its [license](../LICENSE).</sub>

Finds corrupted images and duplicates in medical images on FLAME data nodes. Every node checks its own
images and, optionally, a reference set; images never leave the node. By default, the result per image
contains only opaque IDs, check results and Hamming distances, no file names, paths, UIDs or patient
attributes. File names can be added on request, see [File names in the result](#file-names-in-the-result).

The duplicate check uses the hash of the [MIC-DCT Duplicate Check](https://github.com/MIC-DKFZ/mic-dct)
([website](https://mic-dct.dkfz.de)), so its distances are comparable with the MIC-DCT dataset collection.

## How it works

1. **Input.** The analysis reads the node's S3 data store. DICOM files are found by content (with or without
   `.dcm`), grouped into series and split into single 3D volumes. NIfTI and NRRD are read only when listed in
   `--file_endings`. DICOM is loaded in a separate process, so the analysis keeps answering the node's health
   check during long loads. The log shows the progress per image (counts and times only).
2. **IDs.** Input images get the IDs `case-0001`, `case-0002`, …, reference images `ref-0001`, …; a series
   with several volumes gets `case-0001-1`, `case-0001-2`, … in file order. The mapping from case ID to its
   source (path in the archive, series UID) is stored in node-local storage only
   (`save_intermediate_data(location="local", tag="input-mapping")`), where later analyses of the same project
   can read it. The IDs follow the sorted paths, so the same data always gets the same IDs.
3. **Checks.** An image is corrupted if it contains NaN or infinite values. An image with fewer than
   20 distinct values is marked as a segmentation. Corrupted images and segmentations are not hashed or
   compared: after the crop, the hash of a mask only shows its shape, so masks of different patients would
   match.
4. **Hash.** Each valid image, oriented to LPS, is cropped to the bounding box of the voxels that differ
   from its most frequent value (background, padding), resized to 16 × 16 × 16 voxels, and each of the
   4096 bits says whether a voxel is brighter than the median. The crop keeps large constant regions from
   reducing the hash to the image outline. It is the hash (version 2) of the
   [MIC-DCT Duplicate Check](https://github.com/MIC-DKFZ/mic-dct), so hashes and distances are comparable with it.
5. **Duplicates.** All hashed images of a node, input and reference together, are compared pairwise (exact
   search with FAISS). Two images are duplicates if the Hamming distance of their hashes is at most
   `--distance_threshold`. Images on different nodes are not compared. An image whose hash has no bit set
   (e.g. a blank image) is not compared, as it would match every other such image.

## Running it on the FLAME Hub

1. Select the duplicates master image (`python/use-cases/duplicates` in PrivateAIM/master-images).
2. Upload `analysis.py` and `input_crawler.py` and choose `analysis.py` as the entrypoint.
3. Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--image_data` | all files except the reference file | S3 key of the input images |
| `--reference_data` | `reference_images.tar` | S3 key of the reference images; skipped if not present |
| `--file_endings` | `.dcm` | file types to read, e.g. `.dcm .nii.gz .nii .nrrd` |
| `--distance_threshold` | `100` | pairs with a Hamming distance up to this value are duplicates |
| `--query_keys` | | S3 keys to request; by default the image and reference keys |
| `--report_file_names` | off | add the path inside the archive to each result, see below |

Example: `--file_endings .dcm .nii.gz .nrrd --distance_threshold 80`

Tar archives (also compressed) are unpacked; nested folders and several series per archive are fine.

### File names in the result

> [!WARNING]
> With `--report_file_names`, the path of every image inside its archive **leaves the node** and is visible
> to everyone who can see the result, e.g. `"source": "images.tar/export_001/series_a"`. In medical data,
> folder and file names often contain patient names, patient IDs, dates or DICOM UIDs.
> **Only use it if every participating node has agreed and has checked that its folder and file names contain
> no personal or identifying information.** Rename the data before the upload otherwise. Without the
> option, the result contains opaque IDs only.

## Output

A pickle with a list of one dictionary per node, keyed by image ID, plus a `summary` and the `node_id`:

```python
[
    {
        "case-0001": {"is_corrupted": False, "has_duplicate": True, "duplicates": {"ref-0002": 0}},
        "case-0002": {"is_corrupted": False, "data_type": "SEGMENTATION"},
        "case-0003": {"is_corrupted": True},
        "case-0004": {"basic_error": "Volume has 1 slice(s), fewer than the required 3."},
        "ref-0002": {"is_corrupted": False, "has_duplicate": True, "duplicates": {"case-0001": 0}},
        "summary": {
            "images": {"n_cases": 4, "n_dicom_series": 4, "n_volume_files": 0, "n_invalid": 0,
                       "skipped_files": {"duplicate instance": 120}},
            "references": {"n_cases": 2, "n_dicom_series": 2, "n_volume_files": 0, "n_invalid": 0,
                           "skipped_files": {}},
        },
        "node_id": "8f3c…",
    },
]
```

| Field | Meaning |
|---|---|
| `is_corrupted` | the image contains NaN or infinite values; it is not hashed |
| `data_type` | `"SEGMENTATION"` if the image has fewer than 20 distinct values; it is not hashed |
| `has_duplicate` | at least one other image of the node is within the distance threshold (only for hashed images) |
| `duplicates` | `{image ID: Hamming distance}` of these images; 0 means an identical hash |
| `basic_error` | the input could not be read or used, with the reason |
| `source` | only with `--report_file_names`: the S3 key and the path inside the archive |
| `node_id` | the FLAME ID of the node that sent this entry. The list is not ordered by node, so use this ID to tell the nodes apart |

`summary` has counts per set (images, references), no IDs. `skipped_files` counts files that were not used,
by reason. **`"duplicate instance"`** counts DICOM files whose SOPInstanceUID already occurred in the same set:
a series that is in the images (or in the references) twice is read only once and therefore never shows up
as a duplicate pair, only here. Copies between images and references are compared normally.
If a set cannot be read at all (e.g. an archive with links), its summary only has an `error`; the other set
is still checked.

## Tests

```bash
cd duplicates
pip install pytest  # not part of the master image
python -m pytest tests
```

The tests use synthetic volumes only. Run them in the master image to check the exact package versions.

## License and citation

The code in this folder is under the Apache License 2.0 of this repository. If you use this analysis, please cite
the MIC-DCT paper, which describes the hash and the duplicate check:

```bibtex
@misc{kirchhoff2026datasetcollectionschallengeslargescale,
      title={Dataset Collections: Challenges of Large-Scale Data Aggregation in 3D Medical Image Datasets},
      author={Yannick Kirchhoff and Saikat Roy and Elisa Stegmeier and Hamideh Haghiri and Constantin Ulrich and Maximilian Rouven Rokuss and Tassilo Wald and Karol Gotkowski and Benjamin Hamm and Raphael Stock and Nico Disch and Michael Baumgartner and Dimitrios Bounias and Anand Deshpande and Stefan Dinkelacker and Stefan Dvoretskii and Katharina Eckstein and Selen Erkan and Jessica Kächele and Kim-Celine Kahl and Balint Kovacs and Lucas Kulla and Moritz Langenberg and Philipp Schader and Stephen Schaumann and Dasha Trofimova and Shuhan Xiao and Sebastian Ziegler and David Zimmerer and Marco Nolden and Fabian Isensee and Klaus Maier-Hein and Ralf Floca},
      year={2026},
      eprint={2611.10144},
      archivePrefix={arXiv},
      primaryClass={eess.IV},
      url={https://arxiv.org/abs/2611.10144},
}
```
