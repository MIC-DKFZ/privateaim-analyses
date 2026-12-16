# SPDX-FileCopyrightText: Copyright 2024-2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
import os
import numpy as np
import nibabel as nib
from scipy.stats import kurtosis, skew, zscore
from skimage.filters import laplace
from skimage.measure import shannon_entropy
import torch
from tqdm import tqdm
import nrrd
import concurrent.futures
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import pandas as pd


def calc_img_stats(norm_img):

    stats = {}
    flat_img = norm_img.flatten()
    stats["mean"] = np.mean(norm_img)
    stats["max"] = np.max(norm_img)
    stats["min"] = np.min(norm_img)
    stats["variance"] = np.var(norm_img)
    stats["std"] = np.sqrt(stats["variance"])
    percentiles = np.percentile(norm_img, [10, 25, 50, 75, 90])
    stats["q10"] = percentiles[0]
    stats["q25"] = percentiles[1]
    stats["median"] = percentiles[2]
    stats["q75"] = percentiles[3]
    stats["q90"] = percentiles[4]
    stats["iqr"] = stats["q75"] - stats["q25"]
    stats["skewness"] = skew(flat_img)
    stats["kurtosis"] = kurtosis(flat_img)
    stats["entropy"] = shannon_entropy(norm_img)
    stats["sharpness"] = np.mean(np.abs(laplace(norm_img)))
    stats["energy"] = np.sum(norm_img**2)

    return stats


def check_image_validity(img_arr):
    if np.any(np.isnan(img_arr)) or np.any(np.isinf(img_arr)) or np.any(img_arr is None):
        return False
    return True


def check_image_shape(img_arr):
    if len(np.squeeze(img_arr).shape) < 3:
        return False
    if len(np.squeeze(img_arr).shape) > 5:
        return False
    return True


def check_smallest_shape(img_arr, min_shape=3):
    if np.min(np.squeeze(img_arr).shape) <= min_shape:
        return False
    return True


def check_unqiue_values(img_arr):
    if len(np.unique(img_arr)) < 20:
        return False
    return True


def load_image(file_path, verbose=True):
    try:
        img_arr = None
        if file_path.endswith(".nii") or file_path.endswith(".nii.gz"):
            img_arr = nib.load(file_path).get_fdata(dtype=np.float32)  # float64 doubles the memory
        elif file_path.endswith(".npy"):
            img_arr = np.load(file_path).astype(np.float32)
        elif file_path.endswith(".nrrd"):
            img_arr = nrrd.read(file_path)[0].astype(np.float32)

    except Exception as e:
        if verbose:
            print(f"Error loading {file_path}: {e}")
        return {"img": img_arr, "valid": False, "error": "Could not load image"}

    if not check_image_validity(img_arr):
        return {"img": img_arr, "valid": False, "error": "NaN or Inf values"}
    elif not check_image_shape(img_arr):
        return {"img": img_arr, "valid": False, "error": "Wrong shape"}
    elif not check_smallest_shape(img_arr):
        return {"img": img_arr, "valid": False, "error": "Smallest dimension is 3 or less"}
    elif not check_unqiue_values(img_arr):
        return {"img": img_arr, "valid": False, "error": "Unique values less than 20"}

    return {"img": img_arr, "valid": True, "error": None}


def load_image_from_item(dataset_item, is_normalized=True, to_tensor=False):

    if "image" not in dataset_item:
        file_path = dataset_item["path"]

        load_array = load_image(file_path)
        img_arr = load_array["img"]
        img_valid = load_array["valid"]

        if not img_valid:
            return None

        if is_normalized:
            img_arr = (img_arr - np.min(img_arr)) / (np.max(img_arr) - np.min(img_arr))

    else:

        if is_normalized:
            img_arr = dataset_item["image"]
        else:
            img_arr = dataset_item["orig_image"]

    if to_tensor:
        img_arr = torch.tensor(img_arr)
        if len(img_arr.shape) <= 3:
            img_arr = img_arr.unsqueeze(0).unsqueeze(0)
        # .unsqueeze(0).unsqueeze(0)

    return img_arr


def create_data_item(
    img_arr, img_path, img_id, calc_stats, keep_arrays, add_unnorm_img, to_tensor, img_idx, metadata=None
):
    """
    Create a data item dictionary with the image data and metadata


    Parameters
    ----------
    img_arr : np.ndarray
        The image array
    img_path : str
        The path to the image
    img_id : str
        The unique identifier of the image
    calc_stats : bool
        Whether to calculate image statistics
    keep_arrays : bool
        Whether to keep the image arrays in the dictionary
    add_unnorm_img : bool
        Whether to add the unnormalized image array to the dictionary
    to_tensor : bool
        Whether to convert the image array to a PyTorch tensor
    img_idx : int
        The index of the image in the array (for 4D images)
    metadata : dict
        The metadata of the image

    Returns
    -------
    dict
        The data item dictionary

    """

    if img_idx is not None:
        img_arr = img_arr[img_idx]

    norm_img = (img_arr - np.min(img_arr)) / (np.max(img_arr) - np.min(img_arr))

    if to_tensor:
        norm_img = torch.tensor(norm_img).unsqueeze(0).unsqueeze(0)

    data_item = {
        "is_anomaly": {"s1": 0, "s2": 0, "s3": 0},
        "path": img_path,
        "file_name": f"{img_id}.npy",
        "uid": img_id,
        "Information": None,
    }

    if metadata:
        data_item["metadata"] = metadata

    if calc_stats:
        stats = calc_img_stats(norm_img)
        data_item["stats"] = stats

    if keep_arrays:
        data_item["image"] = norm_img

    if add_unnorm_img:
        data_item["orig_image"] = img_arr

    if not check_image_validity(
        norm_img
    ):  # if the image is completely black (full zeros) this function will return false
        del img_arr
        del norm_img
        return False

    del img_arr
    del norm_img

    return data_item


def load_arrays_into_dataset(dataset, to_tensor=False):

    for id_, item in dataset.items():

        load_array = load_image(item["path"])
        img_arr = load_array["img"]
        img_valid = load_array["valid"]

        if not img_valid:
            continue

        data_item = create_data_item(
            img_arr=img_arr,
            img_path=item["path"],
            img_id=item["uid"],
            calc_stats=False,
            keep_arrays=True,
            add_unnorm_img=False,
            to_tensor=to_tensor,
            img_idx=None,
        )

        item["image"] = data_item["image"]  # only the array; a full update would reset the stage-1 score

    return dataset


def join_datasets(target_dataset, new_dataset, n_to_add=None):

    if n_to_add is None:
        n_to_add = len(new_dataset)

    already_added = 0

    for uids in new_dataset:

        if already_added >= n_to_add:  # check before adding, so a budget of 0 adds nothing
            break

        if uids not in target_dataset:
            target_dataset[uids] = new_dataset[uids]
            already_added += 1

    return target_dataset


def process_file_metadata(
    file_metadata, folder_path, fake_loading, calc_stats, keep_arrays, add_unnorm_img, to_tensor, img_idx
):
    img_path = os.path.join(folder_path, file_metadata["data_storage_filepath"])
    img_id = file_metadata["id"]

    if fake_loading:
        img_arr = np.random.random((128, 128, 128))
        img_valid = True
    else:
        load_array = load_image(img_path)
        img_arr = load_array["img"]
        img_valid = load_array["valid"]

    if not img_valid:  # images not valid
        return (
            img_id,
            {
                "path": img_path,
                "Information": load_array["error"],
                "metadata": file_metadata,
                "uid": img_id,
            },
            None,
        )

    data_item = create_data_item(
        img_arr=img_arr,
        img_path=img_path,
        img_id=img_id,
        calc_stats=calc_stats,
        keep_arrays=keep_arrays,
        add_unnorm_img=add_unnorm_img,
        to_tensor=to_tensor,
        img_idx=img_idx,
        metadata=file_metadata,
    )

    if not data_item:  # this makes sure that full black images are in corrupted_file list
        return (
            img_id,
            {
                "path": img_path,
                "Information": "Full black image",
                "metadata": file_metadata,
                "uid": img_id,
            },
            None,
        )

    return img_id, None, data_item


   
def get_images(
    folder_path,
    calc_stats=False,
    add_unnorm_img=False,
    to_tensor=False,
    img_idx=None,
    keep_arrays=True,
    fake_loading=False,
    preselected_images=None,
):

    if preselected_images is None:
        raise ValueError("preselected_images is required")
    results = preselected_images

    invalid_files = {}
    dataset = {}
    ids_set = set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:  # each worker holds a full volume in memory
        futures = [
            executor.submit(
                process_file_metadata,
                file_metadata,
                folder_path,
                fake_loading,
                calc_stats,
                keep_arrays,
                add_unnorm_img,
                to_tensor,
                img_idx,
            )
            for file_metadata in results
        ]

        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            img_id, invalid_file, data_item = future.result()
            if img_id in ids_set:
                continue

            ids_set.add(img_id)

            if invalid_file:
                invalid_files[img_id] = invalid_file
            else:
                dataset[img_id] = data_item

    return dataset, invalid_files


def prep_dataframe(dataset):
    stats_list = [item["stats"] for item in dataset]
    stats_df = pd.DataFrame(stats_list)

    return stats_df


def calc_lof_scores(X, return_outliers=False):
    lof = LocalOutlierFactor(n_neighbors=20)
    lof_outliers = lof.fit_predict(X)
    lof_scores = -1 * lof.negative_outlier_factor_

    if return_outliers:
        return lof_scores, lof_outliers

    return lof_scores


def calc_iforest_scores(X, return_outliers=False):
    # random_state ensures deterministic results
    iforest = IsolationForest(contamination=0.1, random_state=42)
    iforest.fit(X)
    iforest_outliers = iforest.predict(X)
    iforest_scores = -1 * iforest.score_samples(X)

    if return_outliers:
        return iforest_scores, iforest_outliers

    return iforest_scores


def calc_ocsvm_scores(X, return_outliers=False):
    ocsvm = OneClassSVM(gamma="auto", nu=0.1)
    ocsvm.fit(X)
    ocsvm_outliers = ocsvm.predict(X)
    ocsvm_scores = -1 * ocsvm.decision_function(X)

    if return_outliers:
        return ocsvm_scores, ocsvm_outliers

    return ocsvm_scores


def calc_z_scores(X, return_outliers=False):
    z_scores = np.abs(zscore(X, axis=0))

    # Flag outliers: those with Z-score > 2.5 in any feature
    z_score_outliers = np.any(z_scores > 2.5, axis=1)
    z_scores_continuous = np.nanmax(z_scores, axis=1)

    if return_outliers:
        return z_scores_continuous, z_score_outliers

    return z_scores_continuous


def normalize_and_combine_scores(scores_list):
    # Normalize the scores
    normalized_scores = [zscore(scores) for scores in scores_list]

    # Combine the scores
    combined_scores = np.mean(normalized_scores, axis=0)

    return combined_scores


def get_normal_n_abnormal_sets(dataset, n_normal=200, n_abnormal=40):

    # dataset_list = list(dataset.values())
    dataset_list = [dataset[k] for k in sorted(dataset.keys())] # deterministic

    stats_df = prep_dataframe(dataset_list)
    X = StandardScaler().fit_transform(stats_df.values)  # otherwise "energy" (~1e6) dominates LOF and the SVM

    lof_scores = calc_lof_scores(X)
    iforest_scores = calc_iforest_scores(X)
    ocsvm_scores = calc_ocsvm_scores(X)
    z_scores = calc_z_scores(X)

    combined_score = normalize_and_combine_scores([lof_scores, iforest_scores, ocsvm_scores, z_scores])

    for i, item in enumerate(dataset_list):
        item["is_anomaly"]["s1"] = str(combined_score[i])

    # Get the indices of the top n_abnormal and n_normal scores
    abnormal_indices = np.argsort(combined_score, kind="stable")[::-1][:n_abnormal] # deterministic
    normal_indices = np.argsort(combined_score, kind="stable")[:n_normal]

    abnormal_samples = {dataset_list[i]["uid"]: dataset_list[i] for i in abnormal_indices}
    normal_samples = {dataset_list[i]["uid"]: dataset_list[i] for i in normal_indices}

    for item in dataset_list:
        dataset[item["uid"]]["is_anomaly"]["s1"] = item["is_anomaly"]["s1"]

    return normal_samples, abnormal_samples
