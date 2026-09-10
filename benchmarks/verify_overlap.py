"""Verify and benchmark DiffuEraser's context-overlap bookkeeping, without weights."""

import argparse
import ast
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace


def load_schedule_functions(repo):
    source = (repo / "diffueraser/pipeline_diffueraser.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {"get_frames_context_swap", "_get_context_overlaps"}
    selected = ast.Module(
        body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names],
        type_ignores=[],
    )
    # The schedule only uses np.array(range(...)); lists have identical slicing here.
    namespace = {"np": SimpleNamespace(array=list)}
    exec(compile(selected, str(repo), "exec"), namespace)
    return namespace["get_frames_context_swap"], namespace["_get_context_overlaps"]


def reference_overlaps(contexts):
    counts = {}
    result = []
    for context in contexts:
        # Advanced-index += writes each repeated index once, even if it occurs
        # multiple times in one context. Increment unique indices to match that.
        for frame in set(context):
            counts[frame] = counts.get(frame, 0) + 1
        result.append([i for i, frame in enumerate(context) if counts[frame] > 1])
    return result


def metadata_checks(schedule, optimized):
    cases = [[], [[0, 1]], [[0, 1], [2, 3]], [[0, 1], [0, 1]],
             [[0, 0, 1], [1, 1, 2]], [[0, 2], [1, 3], [2, 4]],
             [[0, 1], [1, 2], [1, 3], [1, 4]]]
    for nframes in (4, 8, 16, 22, 24):
        for total in range(nframes, 301):
            normal, swapped = schedule(total, overlap=nframes // 4, num_frames_per_clip=nframes)
            cases.extend((normal, swapped))
    for contexts in cases:
        actual = optimized(contexts)
        expected = reference_overlaps(contexts)
        assert actual == expected, (contexts, expected, actual)
    return len(cases)


def torch_checks(torch, schedule, optimized, device):
    checked = 0
    for dtype in (torch.float16, torch.float32):
        for total in (22, 23, 33, 44, 45, 66, 100, 250):
            for contexts in schedule(total, overlap=5, num_frames_per_clip=22):
                chunks = [torch.randn((len(c), 4, 3, 5), device=device, dtype=dtype) for c in contexts]
                shape = (total, 4, 3, 5)
                old = blend(torch, chunks, contexts, shape, None)
                new = blend(torch, chunks, contexts, shape, optimized(contexts))
                assert torch.equal(old, new), (dtype, total, "blend result differs")
                checked += 1
    # Also compare metadata directly using actual advanced-index GPU/CPU writes,
    # including duplicate positions, first windows, and disjoint windows.
    edge_cases = [[], [[0, 1]], [[0, 1], [2, 3]], [[0, 1], [0, 1]],
                  [[0, 0, 1], [1, 1, 2]], [[0, 1], [1, 2], [1, 3]]]
    for contexts in edge_cases:
        count = torch.zeros((4, 1, 1, 1), device=device)
        result = []
        for context in contexts:
            count[context, ...] += 1
            result.append([i for i, value in enumerate(count[context, 0, 0, 0]) if value > 1])
        assert result == optimized(contexts)
    return {"bitwise_equal_blend_cases": checked, "torch_metadata_edge_cases": len(edge_cases)}


def blend(torch, chunks, contexts, shape, precomputed):
    value = torch.zeros(shape, dtype=chunks[0].dtype, device=chunks[0].device)
    count = torch.zeros_like(value) if precomputed is None else None
    for j, context in enumerate(contexts):
        latents_j = chunks[j]
        if count is not None:
            count[context, ...] += 1
        if j == 0:
            value[context, ...] += latents_j
        else:
            overlap_index_list = (
                [i for i, number in enumerate(count[context, 0, 0, 0]) if number > 1]
                if precomputed is None else precomputed[j]
            )
            overlap_cur = len(overlap_index_list)
            ratio_next = torch.linspace(0, 1, overlap_cur + 2)[1:-1]
            ratio_pre = 1 - ratio_next
            for i_overlap in overlap_index_list:
                value[context[i_overlap], ...] = (
                    value[context[i_overlap], ...] * ratio_pre[i_overlap]
                    + latents_j[i_overlap, ...] * ratio_next[i_overlap]
                )
            # Preserve the original boundary/overwrite behavior exactly.
            value[context[i_overlap:len(context)], ...] = latents_j[i_overlap:len(context), ...]
    return value


def benchmark(torch, schedule, optimized, device, repeats):
    shape = (250, 4, 45, 80)
    contexts = schedule(shape[0], overlap=5, num_frames_per_clip=22)[0]
    cached = optimized(contexts)
    latents = torch.empty(shape, device=device, dtype=torch.float16)
    count = torch.zeros_like(latents)

    def baseline():
        count.zero_()
        overlaps = []
        for j, context in enumerate(contexts):
            count[context, ...] += 1
            if j:
                overlaps.append([i for i, v in enumerate(count[context, 0, 0, 0]) if v > 1])
        return overlaps

    def changed():
        return [cached[j] for j, _ in enumerate(contexts) if j]

    synchronize = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    assert baseline() == changed()
    timings = {}
    for name, fn in (("baseline", baseline), ("precomputed", changed)):
        for _ in range(3):
            fn()
        samples = []
        for _ in range(repeats):
            synchronize()
            start = time.perf_counter_ns()
            fn()
            synchronize()
            samples.append((time.perf_counter_ns() - start) / 1e6)
        timings[name] = {"median_ms": statistics.median(samples), "samples_ms": samples}

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    counts = {}
    for name, fn in (("baseline", baseline), ("precomputed", changed)):
        synchronize()
        with torch.profiler.profile(activities=activities) as prof:
            fn()
            synchronize()
        counts[name] = {event.key: event.count for event in prof.key_averages()
                        if event.key in ("aten::_local_scalar_dense", "aten::is_nonzero")}

    setup_samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        optimized(contexts)
        setup_samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"scope": "Only overlap bookkeeping; excludes BrushNet/UNet and video inference",
            "shape": shape, "dtype": "float16", "contexts": len(contexts),
            "saved_count_tensor_bytes": latents.numel() * latents.element_size(),
            "one_time_schedule_setup_median_ms": statistics.median(setup_samples),
            "timings": timings, "profiler_scalar_operations": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    schedule, optimized = load_schedule_functions(args.repo)
    pipeline_path = "diffueraser/pipeline_diffueraser.py"
    worktree_diff = subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "HEAD", "--", pipeline_path], cwd=args.repo
    )
    report = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip(),
        "pipeline_has_uncommitted_changes": bool(worktree_diff),
        "pipeline_worktree_diff_sha256": hashlib.sha256(worktree_diff).hexdigest(),
        "pipeline_source_sha256": hashlib.sha256((args.repo / pipeline_path).read_bytes()).hexdigest(),
        "verification_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "platform": platform.platform(),
        "metadata_equivalence_cases": metadata_checks(schedule, optimized),
        "limitations": ["No model weights were loaded; no end-to-end speedup is claimed.",
                        "Existing blend boundary behavior is preserved, including the final overlap overwrite.",
                        "Disjoint/repeated contexts are tested for metadata; full blending uses actual official schedules."],
    }
    if not args.metadata_only:
        import torch
        device = torch.device(args.device)
        report.update(torch_version=torch.__version__, cuda_version=torch.version.cuda, device=str(device))
        if device.type == "cuda":
            report["gpu"] = torch.cuda.get_device_name(device)
        torch.manual_seed(42)
        report["numerical_checks"] = torch_checks(torch, schedule, optimized, device)
        report["benchmark"] = benchmark(torch, schedule, optimized, device, args.repeats)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
