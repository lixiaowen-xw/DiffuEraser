# Context overlap verification

This check compares the original GPU count-tensor bookkeeping with the CPU
overlap schedule in `diffueraser/pipeline_diffueraser.py`. It does not import the
pipeline dependencies or download model weights.

From the repository root:

```bash
# Standard library only: compare overlap metadata over 2,869 schedules.
python benchmarks/verify_overlap.py --metadata-only

# Requires an existing CUDA-enabled PyTorch installation.
python benchmarks/verify_overlap.py --device cuda --output overlap-results.json

# Numerical verification can also run on CPU.
python benchmarks/verify_overlap.py --device cpu --output overlap-cpu-results.json
```

The numerical check compares complete blending outputs with `torch.equal` for
float16/float32, both schedule orders, and several video lengths. Separate
metadata checks cover first windows, repeated frames/contexts, and disjoint
windows. Existing blend arithmetic and its final overlapping-frame overwrite
are preserved; arbitrary unsupported blending schedules are not repaired here.

The microbenchmark times only overlap bookkeeping at a representative latent
shape of `[250, 4, 45, 80]`, with 22 frames per context. The baseline count tensor
is allocated before timing and reset per iteration, as in the original denoising
loop. Each CUDA wall-time sample synchronizes before and after the measurement.
One-time CPU precomputation is reported separately. The report also includes
profiler scalar-operation counts, the removed count tensor's size, the source
commit, and hashes of the source, uncommitted pipeline diff, and check script.

No BrushNet, UNet, VAE, model weights, or video processing is measured. A large
relative improvement in this small bookkeeping section does not establish a
material end-to-end inference speedup. Full acceptance requires a fixed-input
model A/B run with the actual production versions, resolution, and frame count.
