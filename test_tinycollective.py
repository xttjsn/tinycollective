"""Tests for TinyCollective."""

import multiprocessing as mp
import numpy as np
import pytest
import time

# Use spawn to avoid fork issues
mp.set_start_method("spawn", force=True)

from tinycollective import Communicator, launch

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _allreduce_worker(rank, world_size, master_addr, master_port, result_dict, algo, size, use_torch):
    comm = Communicator(rank, world_size, master_addr, master_port)
    if use_torch and HAS_TORCH:
        tensor = torch.ones(size) * (rank + 1)
    else:
        tensor = np.ones(size, dtype=np.float32) * (rank + 1)
    result = comm.allreduce(tensor, algorithm=algo)
    if use_torch and HAS_TORCH:
        result_dict[rank] = result.numpy().tolist()
    else:
        result_dict[rank] = result.tolist()
    comm.destroy()


def _allgather_worker(rank, world_size, master_addr, master_port, result_dict, size):
    comm = Communicator(rank, world_size, master_addr, master_port)
    tensor = np.ones(size, dtype=np.float32) * rank
    gathered = comm.allgather(tensor)
    result_dict[rank] = [g.tolist() for g in gathered]
    comm.destroy()


def _reduce_scatter_worker(rank, world_size, master_addr, master_port, result_dict, size):
    comm = Communicator(rank, world_size, master_addr, master_port)
    tensor = np.ones(world_size * size, dtype=np.float32) * (rank + 1)
    chunk = comm.reduce_scatter(tensor)
    result_dict[rank] = chunk.tolist()
    comm.destroy()


def _broadcast_worker(rank, world_size, master_addr, master_port, result_dict, size):
    comm = Communicator(rank, world_size, master_addr, master_port)
    if rank == 0:
        tensor = np.arange(size, dtype=np.float32)
    else:
        tensor = np.zeros(size, dtype=np.float32)
    result = comm.broadcast(tensor, root=0)
    result_dict[rank] = result.tolist() if hasattr(result, 'tolist') else list(result)
    comm.destroy()


def _run_collective(worker_fn, world_size, port, **kwargs):
    """Run a collective op across processes, return result dict."""
    manager = mp.Manager()
    result_dict = manager.dict()
    procs = []
    for rank in range(world_size):
        p = mp.Process(target=worker_fn,
                       args=(rank, world_size, "127.0.0.1", port, result_dict),
                       kwargs=kwargs)
        p.start()
        procs.append(p)
    for p in procs:
        p.join(timeout=30)
    for i, p in enumerate(procs):
        assert p.exitcode == 0, f"Rank {i} failed with exit code {p.exitcode}"
    return dict(result_dict)


# --- AllReduce Tests ---

@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("algo", ["ring", "tree"])
@pytest.mark.parametrize("size", [10, 1000])
def test_allreduce_numpy(world_size, algo, size):
    port = 30000 + world_size * 100 + (hash(algo) % 50) + size
    results = _run_collective(_allreduce_worker, world_size, port,
                              algo=algo, size=size, use_torch=False)
    expected = sum(range(1, world_size + 1))
    for rank, vals in results.items():
        for v in vals:
            assert abs(v - expected) < 1e-3, f"Rank {rank}: expected {expected}, got {v}"


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
@pytest.mark.parametrize("world_size", [2, 4])
def test_allreduce_torch(world_size):
    port = 31000 + world_size
    results = _run_collective(_allreduce_worker, world_size, port,
                              algo="ring", size=100, use_torch=True)
    expected = sum(range(1, world_size + 1))
    for rank, vals in results.items():
        for v in vals:
            assert abs(v - expected) < 1e-3


# --- AllGather Tests ---

@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("size", [5, 100])
def test_allgather(world_size, size):
    port = 32000 + world_size * 10 + size
    results = _run_collective(_allgather_worker, world_size, port, size=size)
    for rank, gathered in results.items():
        assert len(gathered) == world_size
        for r in range(world_size):
            expected = [float(r)] * size
            assert gathered[r] == pytest.approx(expected, abs=1e-5)


# --- ReduceScatter Tests ---

@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("size", [5, 50])
def test_reduce_scatter(world_size, size):
    port = 33000 + world_size * 10 + size
    results = _run_collective(_reduce_scatter_worker, world_size, port, size=size)
    expected_val = sum(range(1, world_size + 1))
    for rank, vals in results.items():
        for v in vals:
            assert abs(v - expected_val) < 1e-3


# --- Broadcast Tests ---

@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("size", [10, 100])
def test_broadcast(world_size, size):
    port = 34000 + world_size * 10 + size
    results = _run_collective(_broadcast_worker, world_size, port, size=size)
    expected = list(np.arange(size, dtype=np.float32))
    for rank, vals in results.items():
        assert vals == pytest.approx(expected, abs=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
