# SPDX-FileCopyrightText: Copyright 2024-2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
import argparse
import os
from pathlib import PurePosixPath
import shlex
import shutil
import sys
import tempfile

from flame.star import StarAnalyzer, StarAggregator, StarModel
from input_crawler import InputCrawler, InputError, crawl_payload, load_case, save_local_mapping, write_nifti

from stage1 import (
    join_datasets,
    load_image_from_item,
    get_images,
    get_normal_n_abnormal_sets,
)


from stage2 import get_top_n_abnormal_histogram
from stage3 import get_top_n_abnormal_patchcore


SPECTRE_WEIGHTS = "/PatchCore3D/src/model/spectre_backbone_vit_large_patch16_128.pt"


def file_sources(crawl, keys):
    """Case ID → S3 key and path inside the archive. Leaves the node, only used with --report_file_names."""
    sources = {}
    for case in [*crawl.cases, *crawl.invalid]:
        # the crawler stages key number n as input-<n>[-<store>]; show the key name instead
        staged, _, path = case.source.partition("/")
        key = keys[int(staged.split("-")[1])]
        direct = str(PurePosixPath(key)).lstrip("/")  # a file uploaded without a tar is staged under its key
        if path and (direct == path or direct.startswith(path + "/")):
            sources[case.case_id] = path
        else:
            sources[case.case_id] = f"{key}/{path}" if path else key
    return sources


class MyAnalyzer(StarAnalyzer):
    def __init__(self, flame, image_data, pretrained_model_path, n_max_normal, n_review_imgs, file_endings, device_str, report_file_names=False):
        """
        Initializes the Analyzer node.
        
        Args:
            flame: Instance of FlameCoreSDK to interact with the FLAME components.
        """

        super().__init__(flame)

        self.pretrained_model_path = pretrained_model_path
        self.n_max_normal = n_max_normal
        self.file_endings = file_endings
        InputCrawler.from_file_endings(file_endings)  # stops the run here if an ending is not supported
        self.n_review_imgs = n_review_imgs
        self.device_str = device_str
        self.report_file_names = report_file_names

        self.image_data = image_data

        self.staged = tempfile.mkdtemp(prefix="flame_ood_staged_")

        print("Init of analyzer finished ...")


    def load_inputs(self, data):
        """
        Crawls the S3 data and writes every volume as NIfTI into self.staged.

        Returns:
            prepared_inputs (list): {"data_storage_filepath", "id"} per volume.
            invalid_files (dict): Path-free reasons per case/volume ID.
            summary (dict): Crawl counts (no IDs), or {"error": ...} if the input could not be read.
            sources (dict): Case ID → path inside the archive (node-local unless --report_file_names).
        """
        keys = [self.image_data] if self.image_data else sorted({key for source in data for key in source})
        try:
            crawl = crawl_payload(data, keys=keys, file_endings=self.file_endings)
        except InputError as error:  # messages without paths
            return [], {}, {"error": str(error)}, {}
        except Exception as error:
            return [], {}, {"error": f"Input could not be read ({type(error).__name__})."}, {}

        def invalid(img_id, reason):
            return {"Information": reason, "metadata": {"data_storage_filepath": img_id, "id": img_id}, "uid": img_id}

        try:
            save_local_mapping(self.flame, crawl.local_mapping())
            print(f"Found {crawl.summary()}")

            invalid_files, prepared_inputs = {}, []
            for case_id, reason in crawl.invalid_reasons().items():
                invalid_files[case_id] = invalid(case_id, reason)

            for case in crawl.cases:
                try:
                    loaded = load_case(case)
                except Exception as error:
                    # no str(error): SimpleITK/MITK messages can contain paths
                    invalid_files[case.case_id] = invalid(case.case_id, f"Image could not be processed ({type(error).__name__}).")
                    continue
                for img_id, reason in loaded.problems.items():
                    invalid_files[img_id] = invalid(img_id, reason)
                for volume in loaded.volumes:
                    try:
                        nifti_path = write_nifti(volume, os.path.join(self.staged, f"{volume.volume_id}.nii.gz"))
                    except Exception as error:
                        invalid_files[volume.volume_id] = invalid(volume.volume_id, f"Image could not be processed ({type(error).__name__}).")
                        continue
                    prepared_inputs.append({"data_storage_filepath": str(nifti_path), "id": volume.volume_id})

            return prepared_inputs, invalid_files, crawl.summary(), file_sources(crawl, keys)
        finally:
            crawl.cleanup()


    def find_abnormal_samples(self, test_dataset):
        """
        Runs the three OOD stages on the loaded dataset.

        Returns:
            abnormal_samples (dict): Image dicts flagged as anomalies, by ID.
            notes (dict): Summary entries for a skipped ranking or a skipped stage 3.
        """
        n_files = len(test_dataset)

        n_review_imgs = min(self.n_review_imgs, n_files)

        n_review_ab_imgs = n_review_imgs // 2
        max_n_s1 = 0.375 * n_review_ab_imgs
        max_n_s2 = 0.25 * n_review_ab_imgs
        max_n_s3 = 0.375 * n_review_ab_imgs

        n_normal = int(min(self.n_max_normal, n_files // 2))
        n_stage1 = int(min(max_n_s1, n_files * 0.2))
        n_stage2 = int(min(max_n_s2, n_files * 0.1))
        n_stage3 = int(min(max_n_s3, n_files * 0.2))

        abnormal_samples = {}
        if n_stage1 + n_stage2 + n_stage3 == 0:  # fewer than 6 images (or --n_review_imgs below 6): nothing to review
            print("Too few images for a review list, no OOD ranking")
            return abnormal_samples, {"ranking_skipped": "Fewer than 6 valid images or --n_review_imgs below 6, no review list."}

        #### Stage 1

        print("Stage 1")

        s1_normal_dataset, s1_abnormal_dataset = get_normal_n_abnormal_sets(
            test_dataset, n_abnormal=n_stage1, n_normal=n_normal
        )

        abnormal_samples = join_datasets(abnormal_samples, s1_abnormal_dataset)

        print("Stage 1 done")

        #### Stage 2

        print("Stage 2")

        s2_abnormal = get_top_n_abnormal_histogram(s1_normal_dataset, test_dataset, top_n=n_stage2 + len(abnormal_samples))

        abnormal_samples = join_datasets(abnormal_samples, s2_abnormal, n_to_add=n_stage2)

        print("Stage 2 done")

        #### Stage 3

        print("Stage 3")

        last3 = load_image_from_item(next(iter(s1_normal_dataset.values()))).shape[-3:]

        try:
            s3_abnormal = get_top_n_abnormal_patchcore(
                s1_normal_dataset,
                test_dataset,
                last3,
                pretrained_model_path=self.pretrained_model_path,
                device_str=self.device_str,
                top_n=n_stage3 + len(abnormal_samples),
            )
            abnormal_samples = join_datasets(abnormal_samples, s3_abnormal, n_to_add=n_stage3)
        except Exception as e:  # e.g. no reference image large enough, or out of GPU memory: keep stages 1 and 2
            print(f"Stage 3 skipped: {type(e).__name__}")
            return abnormal_samples, {"stage3_error": f"Stage 3 skipped ({type(e).__name__}), the review list has stages 1 and 2 only."}

        print("Stage 3 done")
        print("Abnormal samples:", len(abnormal_samples))
        return abnormal_samples, {}


    def analysis_method(self, data, aggregator_results):
        """
        Performs out-of-distribution anomaly detection analysis on the retrieved data from data sources.

        Args:
            data (list): List of dictionaries, each representing data from one data source.
                        - Each dictionary contains keys as query names and values as the data results.
                        - For example, values may be dicts (FHIR) or strings (S3 archive content).
            aggregator_results: Aggregated results from previous iterations.
                                    - None for the first iteration.
                                    - Contains output from the aggregator’s aggregation_method in later iterations.
        Returns: 
            Dictionary containing the results of the analysis for each image node
                (ood files, invalid files, internal information, anomaly scores and crawl summary).
        """
        try:
            prepared_inputs, crawl_invalid_files, summary, sources = self.load_inputs(data)

            print("Loading dataset")

            test_dataset, loaded_invalid_files = get_images(
                    folder_path="",
                    calc_stats=True,
                    keep_arrays=False,
                    preselected_images=prepared_inputs,
            )
            invalid_files = {**crawl_invalid_files, **loaded_invalid_files}

            print("Dataset loaded:", len(test_dataset))

            abnormal_samples = {}
            try:
                abnormal_samples, notes = self.find_abnormal_samples(test_dataset)
                summary = {**summary, **notes}
            except Exception as error:
                # keep the invalid list and summary; no str(error), messages can contain paths
                print(f"OOD ranking failed: {type(error).__name__}")
                summary = {**summary, "ranking_error": f"OOD ranking failed ({type(error).__name__})."}

            ood_dict, invalid_dict = TaskListGenerator.create_task_list(abnormal_samples.values(), invalid_files)
            internal_info_dict, scores_only = TaskListGenerator.create_internal_info_list(test_dataset, abnormal_samples.values(), invalid_files)
        finally:
            shutil.rmtree(self.staged, ignore_errors=True)

        result = {
            'ood_files':ood_dict, 
            'invalid_files': invalid_dict, 
            'internal_information': internal_info_dict, 
            'scores_only': scores_only,
            'summary': summary,  # counts only; e.g. "duplicate instance" shows DICOM files that occur twice
            'node_id': self.flame.get_id(),  # the result list is not ordered by node
        }
        if self.report_file_names:  # opt-in: paths inside the archive leave the node
            result['sources'] = {img_id: sources[case_id] for img_id in [*scores_only, *invalid_files]
                                 if (case_id := "-".join(img_id.split("-")[:2])) in sources}

        print("Done")

        return result


class MyAggregator(StarAggregator):
    def __init__(self, flame):
        """
        Initializes the custom Aggregator node.

        Args:
            flame: Instance of FlameCoreSDK to interact with the FLAME components.
        """
        super().__init__(flame)

        print("Init of aggregator finished ...")


    def aggregation_method(self, analysis_results):
        """
        Aggregates the analysis results from multiple analyzers into one dictionary.

        Args:
            analysis_results (list): List of dictionaries, each containing results from an analyzer node.

        Returns:
            aggregated (dict): A single dictionary combining all individual results.
        """
        return analysis_results
    

    def has_converged(self, result, last_result, num_iterations=None):
        """
        Checks whether the analysis has converged if 'simple_analysis' in 'StarModel' is set to False.
        Always returns True, since only one iteration round is performed.  

        Returns:
            (bool): True, indicating convergence after a single round.
        """
        return True 


class TaskListGenerator:
    @staticmethod 
    def imgs_list_to_task_list(img_list, add_infos=None, add_scores=None):
        """
        Convert image metadata entries into task dictionaries for downstream processing.

        Args:
            img_list (list): List of image dicts (must include "uid").
            add_infos (bool): Optional dict of extra fields to merge into each task.
            add_scores (bool): If truthy, include anomaly score from img["is_anomaly"] as "AnomalyScores".
        
        Returns: 
            task_list (list): List of task dicts with keys "Name", "Image", and optional extras.
        """
        task_list = []
        for img in img_list:
            task = {
                "Name": img["uid"],
                "Image": img["uid"],  # the node-internal NIfTI copies are deleted after the run
            }
            if "Information" in img and img["Information"]:
                task["Information"] = img["Information"]
            if add_infos:
                task.update(add_infos)
            if add_scores:
                task.update({"AnomalyScores": img["is_anomaly"]})
            task_list.append(task)
        return task_list


    @staticmethod 
    def create_internal_info_list(whole_dataset, abnormal_samples, invalid_files):
        """
        Create the internal information list and the scores of all images.

        Args:
            whole_dataset (dict): Dict of all dataset entries with anomaly scores.
            abnormal_samples (list): List of image dicts flagged as anomalies.
            invalid_files (dict): Dict of invalid files.

        Returns: 
            tuple:
                internal_info_dict (list): Review list and invalid images, with the scores of the review list.
                scores_only (dict): Scores of every valid image.
        """
        internal_info_dict = TaskListGenerator.imgs_list_to_task_list(
                abnormal_samples, add_infos={"Information": "Anomaly detected"}, add_scores=True
            ) + TaskListGenerator.imgs_list_to_task_list(invalid_files.values(), add_infos={"Information2": "Invalid file"})

        scores_only = {k: v["is_anomaly"] for k, v in whole_dataset.items()}

        return internal_info_dict, scores_only


    @staticmethod 
    def create_task_list(abnormal_samples, invalid_files):
        """
        Create the task lists for abnormal and invalid samples.

        Args:
            abnormal_samples (list): List of image dicts flagged as anomalies.
            invalid_files (dict): Dict of invalid file entries.

        Returns:
            tuple:
                ood_dict (list): Tasks of the abnormal samples.
                invalid_dict (list): Tasks of the invalid samples.
        """
        ood_dict = TaskListGenerator.imgs_list_to_task_list(abnormal_samples)

        invalid_dict = TaskListGenerator.imgs_list_to_task_list(invalid_files.values())

        return ood_dict, invalid_dict


def main():
    """
    Entry point to initialize and run the StarModel pipeline.
    Parses console arguments and passes them to MyAnalyzer.
    """
    parser = argparse.ArgumentParser(description="Run StarModel pipeline with custom analyzer parameters.")

    parser.add_argument("--image_data", type=str, default=None, help="S3 key of the input images (default: all files)")
    parser.add_argument("--pretrained_model_path", type=str, default=SPECTRE_WEIGHTS, help="Weights of the SPECTRE backbone used in stage 3 (default: the file in the master image)")
    parser.add_argument("--n_max_normal", type=int, default=200, help="Maximum amount of samples to be used from the dataset while fitting the models")
    parser.add_argument("--n_review_imgs", type=int, default=20, help="How many samples to be reviewed by support members")
    parser.add_argument("--device_str", type=str, default=None, help="Device to run the model on (cpu or cuda:0, default: GPU if available)")
    parser.add_argument("--file_endings", nargs="+", default=None, help="File extensions to include when processing images (default: .dcm)")
    parser.add_argument("--query_keys", nargs="*", default=None, help="Optional S3 keys for StarModel query")
    parser.add_argument("--report_file_names", action="store_true", help="Add the path inside the archive of each image to the result (leaves the node!)")

    argv = sys.argv[1:]
    if len(argv) == 1 and " " in argv[0]:
        argv = shlex.split(argv[0])

    args, unknown = parser.parse_known_args(argv)

    analyzer_kwargs = {'image_data':args.image_data, 
                    'pretrained_model_path': args.pretrained_model_path,
                    'n_max_normal': args.n_max_normal,
                    'n_review_imgs':args.n_review_imgs,
                    'device_str': args.device_str,
                    'file_endings': args.file_endings,
                    'report_file_names': args.report_file_names}

    query = args.query_keys if args.query_keys is not None else [args.image_data] if args.image_data else None

    StarModel(
        analyzer=MyAnalyzer,
        aggregator=MyAggregator,
        data_type='s3',
        query=query,
        simple_analysis=True,
        output_type='pickle',
        analyzer_kwargs=analyzer_kwargs
    )


if __name__ == "__main__":
    main()