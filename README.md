# TinyCollective

**NCCL-like collective communications from scratch — under 1000 lines of Python.**

TinyCollective implements the core collective communication primitives used in distributed deep learning, built on raw TCP sockets to show how they really work under the hood.

## Primitives

| Primitive | Description |
|-----------|-------------|
| **send/recv** | Point-to-point tensor transfer over TCP |
| **AllReduce** | Reduce tensors across all ranks (ring + tree algorithms) |
| **AllGather** | Gather tensors from all ranks to all ranks |
| **ReduceScatter** | Reduce + scatter chunks across ranks |
| **Broadcast** | Send tensor from root to all ranks |
| **Barrier** | Synchronize all ranks |

## How Ring AllReduce Works

Ring AllReduce is the most important collective for distributed training. It's **bandwidth-optimal**: it transfers the minimum amount of data regardless of the number of ranks.

### The Algorithm

Given `N` ranks arranged in a ring, each holding a tensor of size `S`:

**Phase 1: Reduce-Scatter** (N-1 steps)
- Split each tensor into N chunks
- At each step, each rank sends one chunk clockwise and receives one from counter-clockwise
- The received chunk is **added** to the local chunk
- After N-1 steps, rank `i` holds the fully-reduced chunk `i`

```
Step 0:  Rank0[A0 A1 A2]  Rank1[B0 B1 B2]  Rank2[C0 C1 C2]
         send A0→           send B1→          send C2→

Step 1:  Rank0[.. .. A2+C2] Rank1[A0+B0 .. ..] Rank2[.. B1+C1 ..]
         send (A2+C2)→      send (A0+B0)→       send (B1+C1)→

Result:  Rank0[.. .. sum2]  Rank1[sum0 .. ..]   Rank2[.. sum1 ..]
```

**Phase 2: AllGather** (N-1 steps)
- Same ring pattern, but now just **copy** instead of reduce
- After N-1 steps, all ranks have all reduced chunks

### Bandwidth Analysis

- Phase 1: Each rank sends `(N-1)` chunks of size `S/N` = `(N-1)/N × S` total
- Phase 2: Same amount
- **Total per rank: `2(N-1)/N × S`**

This approaches `2S` as N grows — only 2× the tensor size regardless of world size! Compare with naive all-to-one reduce + broadcast which transfers `2(N-1)S`.

### Tree AllReduce

Uses recursive halving-doubling (XOR-based partner selection):
- **Latency optimal**: O(log N) steps vs O(N) for ring
- **Not bandwidth optimal**: transfers `log(N) × S` per rank
- Better for small messages where latency dominates

## Quick Start

```bash
# Demo with 4 ranks
python tinycollective.py 4 demo

# Bandwidth benchmark
python tinycollective.py 4 bench
```

### In Your Code

```python
from tinycollective import Communicator, launch

def train_step(rank, world_size, master_addr, master_port):
    comm = Communicator(rank, world_size, master_addr, master_port)

    gradient = compute_gradient(...)  # numpy array or torch tensor
    avg_gradient = comm.allreduce_ring(gradient) / world_size
    apply_gradient(avg_gradient)

    comm.destroy()

launch(train_step, world_size=4)
```

## Architecture

```
┌─────────────────────────────────────────┐
│           tinycollective.py             │
├─────────────────────────────────────────┤
│  AllReduce (ring)  │  AllReduce (tree)  │
│  AllGather (ring)  │  ReduceScatter     │
│  Broadcast         │  Barrier           │
├─────────────────────────────────────────┤
│         Point-to-Point send/recv        │
├─────────────────────────────────────────┤
│  TCP Sockets + Length-prefix framing    │
│  Tensor serialization (numpy ↔ bytes)   │
├─────────────────────────────────────────┤
│     Rendezvous (rank 0 as master)       │
└─────────────────────────────────────────┘
```

## Tests

```bash
pip install pytest numpy
pytest test_tinycollective.py -v
```

## K8s Deployment

```bash
# Build and deploy to K3s
docker build -t tinycollective:latest .
kubectl apply -f k8s-job.yaml
kubectl logs job/tinycollective-demo
```

## Design Choices

- **Raw TCP sockets** instead of torch.distributed — shows the actual mechanics
- **NumPy + optional PyTorch** — works without GPU, auto-detects torch tensors
- **Spawn-based multiprocessing** — avoids fork() issues with CUDA
- **Rank-0 rendezvous** — simple coordination, no external service needed

## References

- [Bringing HPC Techniques to Deep Learning](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/) — Baidu's ring allreduce blog post
- [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)
- Thakur et al., "Optimization of Collective Communication Operations in MPICH"
