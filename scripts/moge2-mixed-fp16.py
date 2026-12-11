#!/usr/bin/env python3
"""Mixed-precision (fp16) conversion of the official MoGe-2 ViT-B normal ONNX graph for the macOS bundle.

Usage: moge2-mixed-fp16.py <official model.onnx> <output model.onnx>

Run by scripts/inference-bundle.py inside a venv built from the wheels pinned in engines/inference-runtime.json.
The output is byte-deterministic for those wheel versions, and its SHA-256 is pinned in the lock.

What runs in fp16 (benchmark #24, mac-splat next-session-plan/benchmarks/2026-12-11_24_*.md, and #25):
- Only nodes on the image data path, meaning those forward-reachable from `image` without passing through
  Shape/Size. All shape and token-grid arithmetic stays fp32, as in the original graph.
- The converter's default block list, plus the precision-sensitive ops below, also stay fp32. These are the
  decomposed LayerNorm (ReduceMean/Pow/Sqrt), Softmax, Exp, Erf, the reductions, and the mask tail (If/Sigmoid).
  In fp16 on WebGPU/Metal they produced depth outliers of up to 17% (p99); in fp32 they cost nothing measurable.
- Inputs and outputs stay fp32, so the worker interface is unchanged.

The second half of the script works around three defects of onnxconverter-common 1.16 on this graph.
"""
import collections
import sys

import onnx
from onnxconverter_common import float16

SENSITIVE = ["ReduceMean", "Pow", "Sqrt", "Softmax", "Exp", "ReduceL2", "ReduceSum", "Erf", "If", "Sigmoid"]


def subgraphs(node):
    return [a.g for a in node.attribute if a.type == onnx.AttributeProto.GRAPH]


def node_inputs(node):
    """Inputs including values a subgraph reads from the enclosing scope."""
    inputs = {i for i in node.input if i}
    for graph in subgraphs(node):
        inner = {o for x in graph.node for o in x.output}
        for x in graph.node:
            inputs |= {i for i in node_inputs(x) if i not in inner}
    return inputs


def main(src, dst):
    model = onnx.load(src)
    graph = model.graph
    for k, node in enumerate(graph.node):
        if not node.name:  # the converter names its casts after nodes; empty names collide
            node.name = f"_anon_{k}"
    consumers = collections.defaultdict(list)
    for node in graph.node:
        for name in node.input:
            consumers[name].append(node)
    data, todo = set(), ["image"]
    while todo:
        for node in consumers[todo.pop()]:
            if node.name not in data and node.op_type not in ("Shape", "Size"):
                data.add(node.name)
                todo.extend(node.output)
    blocked = [n.name for n in graph.node if n.name not in data]
    model = float16.convert_float_to_float16(
        model, keep_io_types=True, op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST) + SENSITIVE, node_block_list=blocked)
    graph = model.graph

    # Defect 1: a blocked node's output is renamed (X_output_N -> X_output_cast_N) without updating subgraphs that
    # read it from the enclosing scope.
    produced = {o for n in graph.node for o in n.output}

    def fix_refs(g):
        for x in g.node:
            for k, name in enumerate(x.input):
                renamed = name.replace("_output_", "_output_cast_")
                if name and name not in produced and renamed in produced:
                    x.input[k] = renamed
            for inner in subgraphs(x):
                fix_refs(inner)

    for node in graph.node:
        for inner in subgraphs(node):
            fix_refs(inner)

    # Defect 2: inserted casts can follow a node whose subgraph reads them; restore topological order (stable).
    available = {i.name for i in graph.input} | {i.name for i in graph.initializer}
    pending, order = list(graph.node), []
    while pending:
        rest = []
        for node in pending:
            if node_inputs(node) <= available:
                order.append(node)
                available.update(node.output)
            else:
                rest.append(node)
        if len(rest) == len(pending):
            raise SystemExit(f"unresolved inputs after conversion: {[n.name for n in rest][:5]}")
        pending = rest
    del graph.node[:]
    graph.node.extend(order)

    # Defect 3: outputs produced by blocked ops are retyped to fp16 despite keep_io_types; keep them fp32.
    for out in graph.output:
        if out.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            cast = next(n for n in graph.node if out.name in n.output)
            if cast.op_type != "Cast":
                raise SystemExit(f"unexpected producer for output {out.name}: {cast.op_type}")
            next(a for a in cast.attribute if a.name == "to").i = onnx.TensorProto.FLOAT
            out.type.tensor_type.elem_type = onnx.TensorProto.FLOAT

    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, dst)
    print(f"{len(data)} data-path nodes; {len(blocked)} kept fp32 by rule; "
          f"{collections.Counter(n.op_type for n in graph.node)['Cast']} casts", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
