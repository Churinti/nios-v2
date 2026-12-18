"""Export a Riemann EA + log-Euclidean MDM pipeline to a self-contained ONNX graph."""

from __future__ import annotations

from typing import Any

import numpy as np


def export_riemann_onnx(
    path: str,
    *,
    whitener: Any,
    centroids: dict[Any, Any],
    labels: tuple[str, ...],
    metadata: dict[str, str],
    sampling_rate: float,
    window_seconds: float,
    poly_lo: float,
    poly_hi: float,
    cheb_degree: int | None = None,
) -> None:
    import onnx
    from onnx import helper, numpy_helper

    W = np.asarray(whitener, dtype=np.float32)
    ch = W.shape[0]
    K = len(labels)

    # local helpers imported from sibling module
    from .motor_imagery import _upper_index, chebyshev_log_coefficients

    pairs, weights = _upper_index(ch)
    n_feat = len(pairs)
    M = np.zeros((K, n_feat), dtype=np.float32)
    for ki, label in enumerate(labels):
        vec = np.asarray(centroids[label], dtype=np.float32)
        M[ki] = vec
    mnorm = np.sum(M * M, axis=1)

    if cheb_degree is None:
        coeffs, deg, _ = chebyshev_log_coefficients(poly_lo, poly_hi, tol=1e-9)
    else:
        coeffs, deg, _ = chebyshev_log_coefficients(
            poly_lo, poly_hi, tol=1e-9, max_terms=cheb_degree
        )
    c = [float(x) for x in coeffs]

    T = round(window_seconds * sampling_rate)
    samples_minus_1 = float(T - 1) if T > 1 else 1.0

    S = np.zeros((ch * ch, n_feat), dtype=np.float32)
    for idx, (i, j) in enumerate(pairs):
        S[i * ch + j, idx] = weights[idx]
        if i != j:
            S[j * ch + i, idx] = weights[idx]

    I_ch = np.eye(ch, dtype=np.float32)
    scale = float(poly_hi - poly_lo)
    offset = float(poly_hi + poly_lo)

    initializers = [
        numpy_helper.from_array(W.astype(np.float32), "W"),
        numpy_helper.from_array(W.T.copy().astype(np.float32), "WT"),
        numpy_helper.from_array(np.array(samples_minus_1, dtype=np.float32), "samples_minus_1"),
        numpy_helper.from_array(I_ch, "I_ch"),
        numpy_helper.from_array(np.array(scale, dtype=np.float32), "poly_scale"),
        numpy_helper.from_array(np.array(offset, dtype=np.float32), "poly_offset"),
        numpy_helper.from_array(M.astype(np.float32), "M"),
        numpy_helper.from_array(mnorm.reshape(1, -1).astype(np.float32), "mnorm_2d"),
        numpy_helper.from_array(S.astype(np.float32), "S"),
        numpy_helper.from_array(np.array([1, ch * ch], dtype=np.int64), "shape_flat"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axes_1"),
        numpy_helper.from_array(np.array(2.0, dtype=np.float32), "two"),
        numpy_helper.from_array(M.T.copy().astype(np.float32), "MT"),
    ]
    for ki, val in enumerate(c):
        initializers.append(numpy_helper.from_array(np.array(val, dtype=np.float32), f"c{ki}"))

    nodes = []
    nodes.append(helper.make_node("ReduceMean", ["input"], ["mean"], axes=[2], keepdims=1))
    nodes.append(helper.make_node("Sub", ["input", "mean"], ["centered"]))
    nodes.append(helper.make_node("Transpose", ["centered"], ["centered_t"], perm=[0, 2, 1]))
    nodes.append(helper.make_node("MatMul", ["centered", "centered_t"], ["cov_raw"]))
    nodes.append(helper.make_node("Div", ["cov_raw", "samples_minus_1"], ["cov"]))
    nodes.append(helper.make_node("MatMul", ["W", "cov"], ["wcov_tmp"]))
    nodes.append(helper.make_node("MatMul", ["wcov_tmp", "WT"], ["wcov"]))
    nodes.append(helper.make_node("Add", ["wcov", "wcov"], ["two_wcov"]))
    nodes.append(helper.make_node("Mul", ["I_ch", "poly_offset"], ["offI"]))
    nodes.append(helper.make_node("Sub", ["two_wcov", "offI"], ["numerator"]))
    nodes.append(helper.make_node("Div", ["numerator", "poly_scale"], ["x"]))
    nodes.append(helper.make_node("Mul", ["I_ch", "c0"], ["acc"]))
    nodes.append(helper.make_node("Mul", ["x", "c1"], ["term1"]))
    nodes.append(helper.make_node("Add", ["acc", "term1"], ["acc1"]))
    nodes.append(helper.make_node("Identity", ["I_ch"], ["T_prev2"]))
    nodes.append(helper.make_node("Identity", ["x"], ["T_prev1"]))
    acc_name = "acc1"
    prev2_name = "T_prev2"
    prev1_name = "T_prev1"
    for ki in range(2, deg + 1):
        tprod = f"Tprod{ki}"
        twot = f"twoT{ki}"
        tcur = f"Tcur{ki}"
        term = f"term{ki}"
        newacc = f"acc{ki}"
        nodes.append(helper.make_node("MatMul", ["x", prev1_name], [tprod]))
        nodes.append(helper.make_node("Add", [tprod, tprod], [twot]))
        nodes.append(helper.make_node("Sub", [twot, prev2_name], [tcur]))
        nodes.append(helper.make_node("Mul", [tcur, f"c{ki}"], [term]))
        nodes.append(helper.make_node("Add", [acc_name, term], [newacc]))
        prev2_name = prev1_name
        prev1_name = tcur
        acc_name = newacc
    L = acc_name
    nodes.append(helper.make_node("Reshape", [L, "shape_flat"], ["Lflat"]))
    nodes.append(helper.make_node("MatMul", ["Lflat", "S"], ["features"]))
    nodes.append(helper.make_node("MatMul", ["features", "MT"], ["dot"]))
    nodes.append(helper.make_node("Mul", ["features", "features"], ["feat_sq"]))
    nodes.append(helper.make_node("ReduceSum", ["feat_sq", "axes_1"], ["sq"], keepdims=1))
    nodes.append(helper.make_node("Mul", ["dot", "two"], ["two_dot"]))
    nodes.append(helper.make_node("Sub", ["sq", "two_dot"], ["sq_minus"]))
    nodes.append(helper.make_node("Add", ["sq_minus", "mnorm_2d"], ["d2"]))
    nodes.append(helper.make_node("Neg", ["d2"], ["logits"]))
    nodes.append(helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1))
    nodes.append(helper.make_node("ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0))
    # Normalized top-2 distance margin in [0, 1]: 0 = tie, 1 = clear winner.
    # Same scale as the pipeline confidence (0.5 + 0.5 * margin).
    initializers.append(numpy_helper.from_array(np.array([2], dtype=np.int64), "topk_k"))
    initializers.append(numpy_helper.from_array(np.array([0], dtype=np.int64), "margin_i0"))
    initializers.append(numpy_helper.from_array(np.array([1], dtype=np.int64), "margin_i1"))
    initializers.append(numpy_helper.from_array(np.array([1], dtype=np.int64), "margin_axis"))
    initializers.append(
        numpy_helper.from_array(np.array([1], dtype=np.int64), "margin_shape")
    )
    initializers.append(numpy_helper.from_array(np.array(1e-9, dtype=np.float32), "margin_eps"))
    nodes.append(helper.make_node("Sqrt", ["d2"], ["dist"]))
    nodes.append(
        helper.make_node(
            "TopK", ["dist", "topk_k"], ["top2_dist", "top2_idx"], axis=1, largest=0, sorted=1
        )
    )
    nodes.append(
        helper.make_node("Gather", ["top2_dist", "margin_i0"], ["d_first"], axis=1)
    )
    nodes.append(
        helper.make_node("Gather", ["top2_dist", "margin_i1"], ["d_second"], axis=1)
    )
    nodes.append(helper.make_node("Sub", ["d_second", "d_first"], ["d_diff"]))
    nodes.append(helper.make_node("Add", ["d_second", "d_first"], ["d_sum"]))
    nodes.append(helper.make_node("Add", ["d_sum", "margin_eps"], ["d_sum_eps"]))
    nodes.append(helper.make_node("Div", ["d_diff", "d_sum_eps"], ["margin_2d"]))
    nodes.append(helper.make_node("Reshape", ["margin_2d", "margin_shape"], ["margin"]))

    input_info = helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, ch, None])
    out_prob = helper.make_tensor_value_info("probabilities", onnx.TensorProto.FLOAT, [1, K])
    out_label = helper.make_tensor_value_info("label", onnx.TensorProto.INT64, [1])
    out_margin = helper.make_tensor_value_info("margin", onnx.TensorProto.FLOAT, [1])
    graph = helper.make_graph(
        nodes,
        "riemann_mdm",
        [input_info],
        [out_prob, out_label, out_margin],
        initializer=initializers,
    )
    model = helper.make_model(graph, producer_name="nios")
    model.opset_import[0].version = 17
    try:
        model.ir_version = 10
    except Exception:
        pass

    # metadata
    for k, v in metadata.items():
        prop = model.metadata_props.add()
        prop.key = str(k)
        prop.value = str(v)
    # extra
    for k, v in {
        "channels": ",".join(
            str(x)
            for x in (
                metadata.get("channels", "").split(",") if metadata.get("channels") else []
            )
        ),
        "sampling_rate": str(sampling_rate),
        "window_seconds": str(window_seconds),
        "poly_lo": str(poly_lo),
        "poly_hi": str(poly_hi),
        "cheb_degree": str(deg),
        "version": metadata.get("version", "motor_imagery_v2"),
        "pipeline": "riemann_ea_mdm",
    }.items():
        if k in metadata:
            continue
        if k == "channels" and not v:
            continue
        prop = model.metadata_props.add()
        prop.key = k
        prop.value = v

    onnx.save(model, path)
