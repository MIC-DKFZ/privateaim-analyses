# SPDX-FileCopyrightText: Copyright 2024-2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-FileCopyrightText: Copyright 2025 DFrolova
# SPDX-License-Identifier: Apache-2.0 AND MIT
# The histogram functions get_histogram_features and get_histogram_ood_scores are adapted from PatchCore3D
# (https://github.com/DFrolova/PatchCore3D), MIT License, see README.md.
import time
from tqdm import tqdm
import numpy as np
from sklearn.covariance import LedoitWolf
from stage1 import load_image_from_item


def get_histogram_features(dataset, n_bins=128):

    start_time = time.time()
    features = []
    for idx in tqdm(range(len(dataset))):
        item = dataset[idx]

        try:

            if isinstance(item, dict):
                image = load_image_from_item(item)

                # scale to 0-1
                image -= np.min(image)
                image /= np.max(image)

                # compute histogram
                histogram, _ = np.histogram(image, bins=n_bins, range=(0, 1), density=True)
                features.append(histogram)

        except Exception as e:
            print(e)
            print("Error with item", item)

    features = np.array(features)
    print("Training features time", time.time() - start_time)
    print(features.shape)
    return features


def get_histogram_ood_scores(dataset, features):

    start_time = time.time()
    # Shrinkage estimate: the plain covariance is singular, because density histograms always sum to the same value
    estimator = LedoitWolf().fit(features)
    mean_mahalanobis = estimator.location_
    inv_covariance_mahalanobis = estimator.precision_
    print("mean", mean_mahalanobis.shape, "shrinkage", estimator.shrinkage_)

    print("inv_covariance_mahalanobis", inv_covariance_mahalanobis.shape)
    print("Training statistics time", time.time() - start_time)

    start_time = time.time()
    n_bins = features.shape[-1]
    scores = []

    test_features = []
    for idx in tqdm(range(len(dataset))):
        item = dataset[idx]

        try:

            if isinstance(item, dict):
                image = load_image_from_item(item)  # .numpy()
                if image is None:
                    scores.append(0)  # keep one score per item, the caller matches them by index
                    continue

                # scale to 0-1
                image -= np.min(image)
                image /= np.max(image)

                # compute histogram
                histogram, _ = np.histogram(image, bins=n_bins, range=(0, 1), density=True)
                test_features.append(histogram)
                anomaly_score = (
                    (histogram - mean_mahalanobis) @ inv_covariance_mahalanobis @ (histogram - mean_mahalanobis)
                )
                scores.append(anomaly_score)

        except Exception as e:
            print(e)
            print("Error with item", item)
            scores.append(0)

    test_features = np.array(test_features)
    print("Test time", time.time() - start_time)
    print(test_features.shape)

    return np.array(scores)


def get_ood_scores(train_dataset, test_dataset, n_bins=64):

    h_features = get_histogram_features(train_dataset, n_bins=n_bins)

    scores = get_histogram_ood_scores(test_dataset, h_features)

    return scores


def get_top_n_abnormal_histogram(train_dataset, test_dataset, top_n=10):

    train_dataset_list = [train_dataset[k] for k in sorted(train_dataset.keys())]
    test_dataset_list  = [test_dataset[k]  for k in sorted(test_dataset.keys())]

    scores = get_ood_scores(train_dataset_list, test_dataset_list)

    for i, item in enumerate(test_dataset_list):
        item["is_anomaly"]["s2"] = str(scores[i])

    top_n_indices = np.argsort(scores, kind="stable")[::-1][:top_n]
    abnormal_samples = {test_dataset_list[i]["uid"]: test_dataset_list[i] for i in top_n_indices}

    for item in test_dataset_list:
        test_dataset[item["uid"]]["is_anomaly"]["s2"] = item["is_anomaly"]["s2"]

    return abnormal_samples
