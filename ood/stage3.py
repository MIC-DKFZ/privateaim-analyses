# SPDX-FileCopyrightText: Copyright 2024-2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-FileCopyrightText: Copyright 2025 DFrolova
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Partly adapted from PatchCore3D (https://github.com/DFrolova/PatchCore3D), MIT License, see README.md.
import contextlib
import os
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tempfile


import PatchCore3D.src.patchcore3d.common
import PatchCore3D.src.patchcore3d.hist_eq
import PatchCore3D.src.patchcore3d.metrics
import PatchCore3D.src.patchcore3d.patchcore3d
import PatchCore3D.src.patchcore3d.sampler
import PatchCore3D.src.patchcore3d.sample_histograms
import PatchCore3D.src.patchcore3d.utils
from stage1 import load_image_from_item


class Spectre(nn.Module):
    """SPECTRE ViT-Large (CT foundation model, github.com/cclaess/SPECTRE), last-block token map as submodule ``out``.

    By David Zimmerer. Every volume is resized to 128^3 and cut into two 128x128x64 crops, SPECTRE's
    pretraining crop. Output: (B, 1080, 8, 8, 16) tokens. Intensities are expected in [0, 1] (min-max normalised).
    The weights are licensed CC BY-NC-SA 4.0 (non-commercial), see README.md.
    """

    def __init__(self, checkpoint):
        super().__init__()
        from spectre.models import vit_large_patch16_128
        from spectre.presets import BACKBONE_KWARGS

        self.vit = vit_large_patch16_128(checkpoint_path_or_url=checkpoint, dynamic_img_size=True, **BACKBONE_KWARGS)
        self.out = nn.Identity()

    def forward(self, x):
        b = x.shape[0]
        x = F.interpolate(x, size=(128, 128, 128), mode="trilinear", align_corners=False).clamp(0, 1)
        crops = torch.cat([x[..., :64], x[..., 64:]])
        m = self.vit.forward_intermediates(crops, indices=[23], norm=True, stop_early=True, intermediates_only=True)[0]
        return self.out(torch.cat([m[:b], m[b:]], dim=-1))


def get_top_n_abnormal_patchcore(
    train_dataset,
    test_dataset,
    image_shape,
    top_n=10,
    pretrained_model_path="spectre_backbone_vit_large_patch16_128.pt",
    device_str=None,
):

    train_dataset_list = [train_dataset[k] for k in sorted(train_dataset.keys())]
    test_dataset_list  = [test_dataset[k]  for k in sorted(test_dataset.keys())]

    scores = get_patchcore_scores(
        train_dataset_list,
        test_dataset_list,
        image_shape,
        pretrained_model_path=pretrained_model_path,
        device_str=device_str,
    )

    for i, item in enumerate(test_dataset_list):
        item["is_anomaly"]["s3"] = str(scores[i])

    top_n_indices = np.argsort(scores, kind="stable")[::-1][:top_n]

    abnormal_samples = {test_dataset_list[i]["uid"]: test_dataset_list[i] for i in top_n_indices}

    for item in test_dataset_list:
        test_dataset[item["uid"]]["is_anomaly"]["s3"] = item["is_anomaly"]["s3"]

    return abnormal_samples


def get_patchcore_scores(
    train_dataset,
    test_dataset,
    image_shape,
    seed=1234,
    pretrained_model_path="spectre_backbone_vit_large_patch16_128.pt",
    device_str=None,
):

    tmp_proj_dir = tempfile.mkdtemp()

    run_save_path = os.path.join(tmp_proj_dir, "run_save_path")
    os.makedirs(run_save_path, exist_ok=True)

    if device_str is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    if device.type == "cuda" and device.index is None:  # "cuda" without index would become "cuda:None"
        device = torch.device("cuda", torch.cuda.current_device())
    # Device context here is specifically set and used later
    # because there was GPU memory-bleeding which I could only fix with
    # context managers.
    device_context = (
        torch.cuda.device("cuda:{}".format(device.index)) if "cuda" in device.type.lower() else contextlib.suppress()
    )

    print("Evaluating dataset...")
    PatchCore3D.src.patchcore3d.utils.fix_seeds(seed, device)

    try:
        with device_context:
            torch.cuda.empty_cache()
            imagesize = image_shape
            sampler = get_sampler(device)
            PatchCore = get_patchcore(imagesize, sampler, device, pretrained_model_path=pretrained_model_path)
            PatchCore.load_image = lambda item: load_image_from_item(item, to_tensor=True)
            torch.cuda.empty_cache()
            if PatchCore.backbone.seed is not None:
                PatchCore3D.src.patchcore3d.utils.fix_seeds(PatchCore.backbone.seed, device)
            print("Training model")
            torch.cuda.empty_cache()
            PatchCore.fit(train_dataset, run_save_path, saved_features_path=None)

            torch.cuda.empty_cache()

            scores = PatchCore._predict_simple(
                test_dataset,
                run_save_path=run_save_path,
            )
    finally:
        shutil.rmtree(tmp_proj_dir, ignore_errors=True)  # the memory bank features of this run

    return scores


def get_patchcore(
    input_shape,
    sampler,
    device,
    backbone_names=["spectre"],
    pretrained_model_path="spectre_backbone_vit_large_patch16_128.pt",
    layers_to_extract_from=["out"],  # single 1080-dim tokens (patch size 1, no pooling)
    pretrain_embed_dimension=1080,
    target_embed_dimension=1080,
    anomaly_scorer_num_nn=5,
    anomaly_scorer_type="NN",
    patchsize=1,
    faiss_on_gpu=False,
    faiss_num_workers=8,
):
    backbone_names = list(backbone_names)
    if len(backbone_names) > 1:
        layers_to_extract_from_coll = [[] for _ in range(len(backbone_names))]
        for layer in layers_to_extract_from:
            idx = int(layer.split(".")[0])
            layer = ".".join(layer.split(".")[1:])
            layers_to_extract_from_coll[idx].append(layer)
    else:
        layers_to_extract_from_coll = [layers_to_extract_from]

    loaded_patchcores = []
    for backbone_name, layers_to_extract_from in zip(backbone_names, layers_to_extract_from_coll):
        backbone_seed = None
        if ".seed-" in backbone_name:
            backbone_name, backbone_seed = backbone_name.split(".seed-")[0], int(backbone_name.split("-")[-1])

        nn_method = PatchCore3D.src.patchcore3d.common.FaissNN(faiss_on_gpu, faiss_num_workers)

        backbone = Spectre(pretrained_model_path).to(device).eval()
        backbone.name, backbone.seed = backbone_name, backbone_seed

        patchcore_instance = PatchCore3D.src.patchcore3d.patchcore3d.PatchCore3Dc(device)

        patchcore_instance.load(
            backbone=backbone,
            layers_to_extract_from=layers_to_extract_from,
            device=device,
            input_shape=input_shape,
            pretrain_embed_dimension=pretrain_embed_dimension,
            target_embed_dimension=target_embed_dimension,
            patchsize=patchsize,
            featuresampler=sampler,
            anomaly_scorer_num_nn=anomaly_scorer_num_nn,
            anomaly_scorer_type=anomaly_scorer_type,
            nn_method=nn_method,
        )
        loaded_patchcores.append(patchcore_instance)
    return loaded_patchcores[0]


def get_sampler(device, name="approx_greedy_coreset", percentage=0.1):
    if name == "identity":
        return PatchCore3D.src.patchcore3d.sampler.IdentitySampler()
    elif name == "greedy_coreset":
        return PatchCore3D.src.patchcore3d.sampler.GreedyCoresetSampler(percentage, device)
    elif name == "approx_greedy_coreset":
        return PatchCore3D.src.patchcore3d.sampler.ApproximateGreedyCoresetSampler(percentage, device)
    elif name == "random":
        return PatchCore3D.src.patchcore3d.sampler.RandomSampler(percentage)
