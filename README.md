# PyTorch Internals Experiments

Small hands-on experiments on three ideas from the paper
[PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)
(Paszke et al., NeurIPS 2019).

These are educational experiments. They are **not** a reproduction of the paper's benchmarks.

## What is inside

The notebook `pytorch_autograd_caching_async.ipynb` has three experiments:

1. **Autograd overhead (CPU):** forward pass with and without gradient tracking, and forward + backward.
2. **CUDA caching allocator:** how `memory_allocated()` and `memory_reserved()` change when tensors are created and deleted.
3. **Asynchronous GPU execution:** timing GPU work with and without `torch.cuda.synchronize()`.

## Environment

- GPU: NVIDIA RTX A4000 Laptop GPU
- PyTorch: 2.13.0+cu126
- CUDA (used by PyTorch): 12.6
- Python: 3.13.14

The notebook prints the PyTorch and CUDA versions in its first code cell.

## Main results

### Asynchronous execution (GPU)

100 matrix multiplications of size 4096×4096, after a warm-up, median of 5 runs:

| Measurement | Median time |
|---|---:|
| Without `torch.cuda.synchronize()` | 3.358 ms |
| With `torch.cuda.synchronize()` | 1843.655 ms |

- Without synchronization, the timer measures mostly the time the CPU needs to submit the operations to the GPU. It is **not** the GPU execution time.
- With synchronization, the CPU waits for the GPU to finish, so the time includes the execution of the operations.

### Caching allocator (GPU)

A 4096×4096 `float32` tensor uses 64 MiB.

| Stage | Allocated | Reserved |
|---|---:|---:|
| Baseline | 0 MiB | 0 MiB |
| After creating the first tensor | 64 MiB | 64 MiB |
| After deleting the first tensor | 0 MiB | 64 MiB |
| After creating a second tensor of the same size | 64 MiB | 64 MiB |
| After deleting it and calling `empty_cache()` | 0 MiB | 0 MiB |

After deleting the tensor, the reserved memory stayed at 64 MiB, and a new tensor of the same size did not increase it. This is consistent with the allocator reusing cached memory.

### Autograd (CPU)

1024×1024 matrix multiplication, 100 iterations per run, average of 5 runs:

| Case | Average time per iteration |
|---|---:|
| Forward without Autograd | 4.730 ms |
| Forward with Autograd | 4.829 ms |
| Forward + `sum()` + Backward | 16.018 ms |

- The difference between the first two cases is small and changed order between two runs of the notebook, so I treat it as noise.
- The third case includes `sum()` and gradient resets, so it does not measure `backward()` alone.

## Limitations

- Single GPU, random tensors, one operation type (matrix multiplication).
- Results depend on the hardware and the environment.
- My first async attempt had no warm-up and no repeated runs, and gave different numbers (0.231 s without sync, 1.958 s with sync). The warm-up and the repeated runs were added after that.

## How to run

1. Install PyTorch with CUDA support and Jupyter.
2. Open `pytorch_autograd_caching_async.ipynb`.
3. Run all cells. The memory and async experiments need a CUDA GPU.

## Reference

Paszke, A. et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019. https://arxiv.org/abs/1912.01703
