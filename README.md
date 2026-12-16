# privateaim-analyses

<sub>Copyright German Cancer Research Center (DKFZ) and contributors. Please make sure that your usage of this code is in compliance with its [license](LICENSE).</sub>

Medical imaging analyses for FLAME (Federated Learning and Analysis in Medicine), the analysis platform of
[PrivateAIM](https://privateaim.de) (Privacy-Preserving Analytics in Medicine). The analyses are developed by the
Division of Medical Image Computing (MIC) at the German Cancer Research Center (DKFZ).

Each analysis runs on the data nodes of a FLAME project. Images never leave the node, only the analysis results do.

| Analysis | What it does |
|---|---|
| [duplicates](duplicates/) | finds corrupted images and duplicates between images and a reference set |
| [ood](ood/) | out-of-distribution (anomaly) detection in 3D medical images |
| [nnunet-liver](nnunet-liver/) | liver and liver tumour segmentation with nnU-Net |

Body part regression for CT runs on FLAME as well. Its analysis lives in the
[BodyPartRegression](https://github.com/MIC-DKFZ/BodyPartRegression/tree/feature-flame/flame) repository (branch `feature-flame`, folder `flame/`).

The analyses read images from the project's S3 data store, in any folder structure and also inside tar
archives. FHIR data stores are not supported.

| Analysis | DICOM | NIfTI | NRRD |
|---|---|---|---|
| duplicates, OOD, BPR | on | off, switch on with `--file_endings` | off, switch on with `--file_endings` |
| nnunet-liver | on | off, switch on with `--file_endings` | not supported |

Results contain counts, scores and opaque case IDs only, no file names, paths or DICOM tags. The mapping from
IDs to files stays on the node. Exceptions are opt-in and described in each analysis README. Each node's result
also has its FLAME node ID (`node_id`), because the aggregator does not return the results in node order.

## Getting started

To run an analysis in a FLAME project, select its master image on the Hub, upload the files its README lists
and choose `analysis.py` as the entrypoint. The master images are maintained in
[PrivateAIM/master-images](https://github.com/PrivateAIM/master-images), and each analysis README names its image.
The [FLAME documentation](https://docs.privateaim.net/) describes projects, nodes and the Hub.

Each analysis has tests on synthetic data (`python -m pytest tests` in its folder).

## Layout

```
<analysis>/
  analysis.py        entrypoint, uploaded to the FLAME Hub
  input_crawler.py   input handling, uploaded with analysis.py
  *.py               further modules of the analysis (OOD stages, nnU-Net conversion), uploaded as well
  tests/             tests on synthetic data
  README.md          usage
```

Duplicate detection and the OOD pipeline share the same `input_crawler.py`. nnU-Net has its own, as it converts
DICOM series with the MITK file converter.

## License

Apache License 2.0, see [LICENSE](LICENSE). Third-party components and model weights keep their own
licenses, listed in the folder of the analysis that uses them. Some pretrained weights used by the master
images are licensed for non-commercial use only. Check the analysis README before any commercial use.

## Funding

This work is funded by the Medical Informatics Initiative project "PrivateAIM" (funding number 01ZZ2316M).

## Contact

[Elisa Stegmeier](mailto:elisa.stegmeier@dkfz-heidelberg.de), Division of Medical Image Computing, German Cancer Research Center (DKFZ)
