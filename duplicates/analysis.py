# SPDX-FileCopyrightText: Copyright 2025-2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
import argparse
import shlex
import sys
import time
from pathlib import PurePosixPath

import faiss
import numpy as np
from flame.star import StarAnalyzer, StarAggregator, StarModel
from skimage.transform import resize

from input_crawler import InputCrawler, InputError, crawl_payload, load_case, save_local_mapping

# Edge length of the hash cube: 16 gives 4096 bits. Fixed, the distance threshold is chosen for it.
HASH_SIZE = 16


def crop_to_content(image):
    """The bounding box of the voxels that differ from the image's most frequent value.

    Without it, an image whose fill value, padding or background covers about half of the volume or more would
    get the median of that value, and its hash would show only the outline, the same for different patients.
    The most frequent value is counted on all voxels."""
    values, counts = np.unique(image, return_counts=True)
    inside = image != values[np.argmax(counts)]
    if not inside.any():
        return image
    box = []
    for axis in range(3):
        hits = np.flatnonzero(inside.any(axis=tuple(a for a in range(3) if a != axis)))
        box.append(slice(hits[0], hits[-1] + 1))
    return image[tuple(box)]


def calculate_hash(image):
    """
    the function which calculates the actual hashes (hash version 2: cropped to the content before the resize).
    Really important to keep this consistent over the whole dataset.
    :param image: the image as a numpy array in (z, y, x) order, oriented to LPS
    :return: the hash as a flattened numpy boolean array.
    """
    image = crop_to_content(image)
    # Resize all images to manageable size, and all images to the same dimensionality, so we can compare them
    image_resized = resize(image, (HASH_SIZE,) * 3, 3, mode="edge", anti_aliasing=False) # anti_aliasing=False is important!!!
    median_intensity = np.median(image_resized)
    hash = np.zeros_like(image_resized, dtype=np.uint8)
    # the hash is the down-sampled voxels which are above or below the median of the image.
    hash[image_resized > median_intensity] = 1
    hash = hash.flatten()
    return hash


def find_duplicates(hashes, distance_threshold=100):
    """
    Finds all pairs of hashes within the distance threshold (exact faiss range search), as in MIC-DCT's find_pairs.py.
    :param hashes: dictionary {image id: hash}.
    :param distance_threshold: pairs with a Hamming distance up to this value are duplicates.
    :return: dictionary {image id: {duplicate id: distance}}.
    """
    ids = sorted(hashes)
    duplicates = {img_id: {} for img_id in ids}
    if len(ids) < 2:
        return duplicates

    packed = np.packbits(np.stack([hashes[img_id] for img_id in ids]), axis=1)
    index = faiss.IndexBinaryFlat(packed.shape[1] * 8)
    index.add(packed)
    limits, distances, neighbours = index.range_search(packed, distance_threshold + 1)  # the radius is exclusive

    for i, img_id in enumerate(ids):
        for j in range(limits[i], limits[i + 1]):
            if neighbours[j] != i:
                duplicates[img_id][ids[neighbours[j]]] = int(distances[j])
    return duplicates


def check_image_validity(img_arr):
    if np.any(np.isnan(img_arr)) or np.any(np.isinf(img_arr)):
        return False
    return True


def check_unique_values(img_arr):
    if len(np.unique(img_arr)) < 20:
        return False
    return True


def run_basic_checks(img_arr):

    update_fields = {"is_corrupted": not check_image_validity(img_arr)}

    if not update_fields["is_corrupted"] and not check_unique_values(img_arr):
        update_fields["data_type"] = "SEGMENTATION"

    return update_fields


class MyAnalyzer(StarAnalyzer):
    def __init__(self, flame, image_data, reference_data, distance_threshold, file_endings, report_file_names=False):
        """
        Initializes the Analyzer node.
        :param flame: Instance of FlameCoreSDK to interact with the FLAME components.
        """

        super().__init__(flame)

        self.distance_threshold = distance_threshold
        self.file_endings = file_endings
        InputCrawler.from_file_endings(file_endings)  # stops the run here if an ending is not supported
        self.report_file_names = report_file_names

        self.image_data = image_data
        self.reference_data = reference_data

        print("Init of analyzer finished ...")

    def hash_images(self, data, keys, id_prefix, results, hashes):
        """
        Loads all images of the given S3 keys, runs the basic checks and computes the hashes.

        :param data: List of dictionaries, one per data source.
        :param keys: S3 keys to load (archives or single files).
        :param id_prefix: Prefix of the image ids ("case" or "ref").
        :param results: Result dictionary, filled per image id.
        :param hashes: Hash dictionary, filled per image id.
        :return: Mapping of image ids to their source, kept on the node, and the crawl summary (counts only).
        """
        try:
            crawl = crawl_payload(data, keys=keys, file_endings=self.file_endings, id_prefix=id_prefix)
        except InputError as error:  # messages without paths
            return {}, {"error": str(error)}
        except Exception as error:
            return {}, {"error": f"Input could not be read ({type(error).__name__})."}
        print(f"Found {id_prefix}: {crawl.summary()}")

        try:
            for img_id, reason in crawl.invalid_reasons().items():
                results[img_id] = {"basic_error": reason}

            for index, case in enumerate(crawl.cases, 1):
                start = time.monotonic()
                try:
                    loaded = load_case(case, orient="LPS")
                except Exception as error:
                    # no str(error): SimpleITK/MITK messages can contain paths
                    results[case.case_id] = {"basic_error": f"Image could not be processed ({type(error).__name__})."}
                    continue
                for img_id, reason in loaded.problems.items():
                    results[img_id] = {"basic_error": reason}

                for volume in loaded.volumes:
                    try:
                        img_arr = volume.array()
                        results[volume.volume_id] = run_basic_checks(img_arr)
                        # the cropped hash of a segmentation only shows the mask shape, so masks of different patients collide
                        if not results[volume.volume_id]["is_corrupted"] and "data_type" not in results[volume.volume_id]:
                            hash_bits = calculate_hash(img_arr)
                            if hash_bits.min() == hash_bits.max():  # all bits 0 would match every other empty hash
                                results[volume.volume_id]["basic_error"] = "Empty hash (e.g. a blank image), not compared."
                            else:
                                hashes[volume.volume_id] = hash_bits
                    except Exception as error:
                        results[volume.volume_id] = {"basic_error": f"Image could not be processed ({type(error).__name__})."}
                        hashes.pop(volume.volume_id, None)
                print(f"Processed {id_prefix} {index}/{len(crawl.cases)} in {time.monotonic() - start:.1f} s")

            if self.report_file_names:  # opt-in: paths inside the archive leave the node
                sources = {case.case_id: case.source for case in [*crawl.cases, *crawl.invalid]}
                for img_id in results:
                    case_id = "-".join(img_id.split("-")[:2])  # case-0001-2 belongs to case-0001
                    if case_id in sources:
                        # the crawler stages key number n as input-<n>[-<store>]; show the key name instead
                        staged, _, path = sources[case_id].partition("/")
                        key = keys[int(staged.split("-")[1])]
                        direct = str(PurePosixPath(key)).lstrip("/")  # a file uploaded without a tar is staged under its key
                        if path and (direct == path or direct.startswith(path + "/")):
                            results[img_id]["source"] = path
                        else:
                            results[img_id]["source"] = f"{key}/{path}" if path else key
            return crawl.local_mapping(), crawl.summary()
        finally:
            crawl.cleanup()

    def analysis_method(self, data, aggregator_results):
        """
        Performs analysis on the retrieved data from data sources, including image validity checks and duplicate detection.
        Every image is compared with every other image (input images and reference images).

        :param data: List of dictionaries, each representing data from one data source.
                    - Each dictionary contains keys as query names and values as the data results.
                    - For example, values may be dicts (FHIR) or strings (S3 archive content).
        :param aggregator_results: Aggregated results from previous iterations.
                                - None for the first iteration.
                                - Contains output from the aggregator’s aggregation_method in later iterations.
        :return: Dictionary containing the results of the analysis for each image,
                e.g., check results and the ids of its duplicates.
        """

        results = {}
        hashes = {}
        image_keys = [self.image_data] if self.image_data else sorted({key for source in data for key in source} - {self.reference_data})
        mapping, summary = {}, {}
        mapping["images"], summary["images"] = self.hash_images(data, image_keys, "case", results, hashes)
        if any(self.reference_data in source for source in data):
            mapping["references"], summary["references"] = self.hash_images(data, [self.reference_data], "ref", results, hashes)
        save_local_mapping(self.flame, mapping)

        all_duplicates = find_duplicates(hashes, self.distance_threshold)
        for img_id, duplicates in all_duplicates.items():
            results[img_id]["has_duplicate"] = bool(duplicates)
            results[img_id]["duplicates"] = duplicates
        print(f"Compared {len(hashes)} images, duplicate pairs: {sum(map(len, all_duplicates.values())) // 2}")

        # counts only; e.g. "duplicate instance" shows DICOM files that occur twice in the same set
        results["summary"] = summary
        results["node_id"] = self.flame.get_id()  # the result list is not ordered by node
        return results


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
    Entry point to initialize and run the StarModel pipeline.
    Parses console arguments and passes them to MyAnalyzer.
    """
    parser = argparse.ArgumentParser(description="Run StarModel pipeline with custom analyzer parameters.")

    parser.add_argument("--image_data", type=str, default=None, help="S3 key of the input images (default: all files except the reference file)")
    parser.add_argument("--reference_data", type=str, default="reference_images.tar", help="Path to the optional reference images tar file")

    parser.add_argument("--distance_threshold", type=int, default=100, help="Pairs with a Hamming distance up to this value are duplicates")
    parser.add_argument("--file_endings", nargs="+", default=None, help="List of file endings to process (default: .dcm)")
    parser.add_argument("--report_file_names", action="store_true", help="Add the path inside the archive to each result (leaves the node!)")
    parser.add_argument("--query_keys", nargs="*", default=None, help="Optional S3 keys for StarModel query")

    argv = sys.argv[1:]
    if len(argv) == 1 and " " in argv[0]:
        argv = shlex.split(argv[0])

    args, unknown = parser.parse_known_args(argv)

    analyzer_kwargs = {'image_data': args.image_data,
                       'reference_data': args.reference_data,
                       'distance_threshold': args.distance_threshold,
                       'file_endings': args.file_endings,
                       'report_file_names': args.report_file_names}

    query = args.query_keys if args.query_keys is not None else [args.image_data, args.reference_data] if args.image_data else None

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
