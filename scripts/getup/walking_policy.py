# Copyright (c) 2026, Menlo Research.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Small policy loaders shared by get-up tools that drive a walking policy."""

from __future__ import annotations

import torch


def load_plain_onnx_mlp(path: str, device: str | torch.device) -> torch.nn.Module:
    """Load Cyclotron's Gemm/Elu walking export as a native Torch module.

    ONNX Runtime is intentionally unnecessary for batched simulator collection.
    Unsupported graph operations fail closed instead of producing subtly wrong
    actions.
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(path)
    initializers = {
        initializer.name: torch.from_numpy(numpy_helper.to_array(initializer).copy())
        for initializer in model.graph.initializer
    }
    layers: list[torch.nn.Module] = []
    for node in model.graph.node:
        if node.op_type == "Gemm":
            trans_b = next((attribute.i for attribute in node.attribute if attribute.name == "transB"), 0)
            if trans_b != 1:
                raise NotImplementedError(f"ONNX Gemm {node.name!r} has transB={trans_b}; expected 1")
            weight = initializers[node.input[1]]
            bias = initializers[node.input[2]] if len(node.input) > 2 else None
            out_features, in_features = weight.shape
            linear = torch.nn.Linear(in_features, out_features, bias=bias is not None)
            with torch.no_grad():
                linear.weight.copy_(weight)
                if bias is not None:
                    linear.bias.copy_(bias)
            layers.append(linear)
            continue
        if node.op_type == "Elu":
            alpha = next((attribute.f for attribute in node.attribute if attribute.name == "alpha"), 1.0)
            layers.append(torch.nn.ELU(alpha=alpha))
            continue
        if node.op_type == "Identity":
            continue
        raise NotImplementedError(f"unsupported ONNX operation {node.op_type!r}; expected only Gemm, Elu, and Identity")

    policy = torch.nn.Sequential(*layers).to(device)
    policy.eval()
    return policy
