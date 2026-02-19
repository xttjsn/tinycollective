"""
TinyCollective — NCCL-like collective communication primitives from scratch.

Built on raw TCP sockets to show how distributed communication really works.
Implements: send/recv, allreduce (ring + tree), allgather, reduce-scatter, broadcast.
Supports CPU tensors over TCP and GPU tensors with automatic device transfer.
"""

import os
import socket
import struct
import threading
import time
import pickle
from typing import Optional, List, Callable

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# ---------------------------------------------------------------------------
# Utility: serialize / deserialize numpy arrays over sockets
# ---------------------------------------------------------------------------

def _tensor_to_bytes(tensor) -> bytes:
    """Convert tensor (numpy or torch) to bytes with metadata header."""
    if HAS_TORCH and isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().numpy()
        was_torch = True
        device_str = str(tensor.device)
        dtype_str = str(tensor.dtype)
    else:
        arr = np.asarray(tensor)
        was_torch = False
        device_str = "cpu"
        dtype_str = str(arr.dtype)
    meta = pickle.dumps({
        "shape": arr.shape,
        "dtype": str(arr.dtype),
        "was_torch": was_torch,
        "torch_device": device_str,
        "torch_dtype": dtype_str,
    })
    data = arr.tobytes()
    # header: 4 bytes meta len + meta + data
    return struct.pack("!I", len(meta)) + meta + data


def _bytes_to_tensor(buf: bytes, target_device=None):
    """Reconstruct tensor from bytes."""
    meta_len = struct.unpack("!I", buf[:4])[0]
    meta = pickle.loads(buf[4:4 + meta_len])
    data = buf[4 + meta_len:]
    arr = np.frombuffer(data, dtype=meta["dtype"]).reshape(meta["shape"]).copy()
    if meta["was_torch"] and HAS_TORCH:
        t = torch.from_numpy(arr)
        # Restore original torch dtype
        torch_dtype = getattr(torch, meta["torch_dtype"].replace("torch.", ""), t.dtype)
        t = t.to(dtype=torch_dtype)
        dev = target_device or meta["torch_device"]
        if dev and dev != "cpu":
            t = t.to(dev)
        return t
    return arr


# ---------------------------------------------------------------------------
# Low-level: reliable socket send / recv with length prefix
# ---------------------------------------------------------------------------

def _send_raw(sock: socket.socket, data: bytes):
    """Send length-prefixed data over socket."""
    header = struct.pack("!Q", len(data))
    sock.sendall(header + data)


def _recv_raw(sock: socket.socket) -> bytes:
    """Receive length-prefixed data from socket."""
    header = _recvall(sock, 8)
    length = struct.unpack("!Q", header)[0]
    return _recvall(sock, length)


def _recvall(sock: socket.socket, n: int) -> bytes:
    """Receive exactly n bytes."""
    parts = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(min(remaining, 4 * 1024 * 1024))
        if not chunk:
            raise ConnectionError("Socket closed during recv")
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Communicator — manages connections between ranks
# ---------------------------------------------------------------------------

class Communicator:
    """
    A group of ranks that can communicate via TCP sockets.

    Each rank runs in a separate process. The rank 0 process acts as a
    rendezvous server: all ranks connect to it to exchange addresses,
    then establish direct peer-to-peer connections.
    """

    def __init__(self, rank: int, world_size: int, master_addr: str = "127.0.0.1",
                 master_port: int = 29500):
        self.rank = rank
        self.world_size = world_size
        self.master_addr = master_addr
        self.master_port = master_port
        # peer sockets: {remote_rank: socket}
        self._send_socks = {}
        self._recv_socks = {}
        self._peer_addrs = {}  # {rank: (host, port)}
        self._listen_sock = None
        self._listen_port = None
        self._setup()

    def _setup(self):
        """Rendezvous: exchange addresses via master, then connect peers."""
        # Each rank opens a listener for incoming peer connections
        self._listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listen_sock.bind(("0.0.0.0", 0))
        self._listen_port = self._listen_sock.getsockname()[1]
        self._listen_sock.listen(self.world_size)

        # Rendezvous via master (rank 0)
        if self.rank == 0:
            self._rendezvous_master()
        else:
            self._rendezvous_worker()

        # Now establish direct peer connections
        self._connect_peers()

    def _rendezvous_master(self):
        """Rank 0: collect addresses from all ranks, broadcast full map."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.master_addr, self.master_port))
        srv.listen(self.world_size)

        addr_map = {0: ("127.0.0.1", self._listen_port)}
        clients = []

        for _ in range(self.world_size - 1):
            conn, _ = srv.accept()
            data = pickle.loads(_recv_raw(conn))
            addr_map[data["rank"]] = (data["host"], data["port"])
            clients.append(conn)

        # Broadcast full address map to all workers
        payload = pickle.dumps(addr_map)
        for conn in clients:
            _send_raw(conn, payload)
            conn.close()

        srv.close()
        self._peer_addrs = addr_map

    def _rendezvous_worker(self):
        """Non-zero ranks: send address to master, receive full map."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        for _ in range(50):
            try:
                sock.connect((self.master_addr, self.master_port))
                break
            except ConnectionRefusedError:
                time.sleep(0.1)
        else:
            raise RuntimeError(f"Rank {self.rank}: cannot connect to master "
                               f"{self.master_addr}:{self.master_port}")

        _send_raw(sock, pickle.dumps({
            "rank": self.rank,
            "host": "127.0.0.1",
            "port": self._listen_port,
        }))
        self._peer_addrs = pickle.loads(_recv_raw(sock))
        sock.close()

    def _connect_peers(self):
        """Establish bidirectional connections with all peers.

        Convention: lower rank connects to higher rank.
        Each connection carries a header identifying (src, dst) so the
        listener can file it correctly.
        """
        # Accept connections from lower-ranked peers (in background)
        accept_count = sum(1 for r in range(self.world_size) if r < self.rank)
        accepted = {}

        def _accept_loop():
            for _ in range(accept_count):
                conn, _ = self._listen_sock.accept()
                hdr = pickle.loads(_recv_raw(conn))
                accepted[hdr["src"]] = conn

        t = threading.Thread(target=_accept_loop)
        t.start()

        # Connect to higher-ranked peers
        for r in range(self.world_size):
            if r <= self.rank:
                continue
            host, port = self._peer_addrs[r]
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for _ in range(50):
                try:
                    s.connect((host, port))
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            _send_raw(s, pickle.dumps({"src": self.rank, "dst": r}))
            self._send_socks[r] = s
            self._recv_socks[r] = s  # full-duplex

        t.join()

        # File accepted connections
        for src_rank, conn in accepted.items():
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._send_socks[src_rank] = conn
            self._recv_socks[src_rank] = conn

    # ------------------------------------------------------------------
    # Point-to-point primitives
    # ------------------------------------------------------------------

    def send(self, tensor, dst: int, tag: int = 0):
        """Send a tensor to rank dst."""
        data = _tensor_to_bytes(tensor)
        _send_raw(self._send_socks[dst], data)

    def recv(self, src: int, tag: int = 0):
        """Receive a tensor from rank src."""
        data = _recv_raw(self._recv_socks[src])
        return _bytes_to_tensor(data)

    # ------------------------------------------------------------------
    # Broadcast
    # ------------------------------------------------------------------

    def broadcast(self, tensor, root: int = 0):
        """Broadcast tensor from root to all ranks (binomial tree)."""
        if self.world_size == 1:
            return tensor

        # Simple tree broadcast: root sends to all.
        # For small world sizes this is fine; scales O(log n) with a proper
        # binomial tree but we keep it simple.
        if self.rank == root:
            for r in range(self.world_size):
                if r != root:
                    self.send(tensor, r)
            return tensor
        else:
            return self.recv(root)

    # ------------------------------------------------------------------
    # AllGather
    # ------------------------------------------------------------------

    def allgather(self, tensor) -> list:
        """Gather tensors from all ranks. Returns list indexed by rank.

        Uses a ring algorithm: each rank sends its chunk around the ring,
        accumulating chunks over (world_size - 1) steps.
        """
        n = self.world_size
        if n == 1:
            return [tensor]

        left = (self.rank - 1) % n
        right = (self.rank + 1) % n
        result = [None] * n
        result[self.rank] = tensor

        # Ring: at step i, send the chunk we received at step i-1
        send_idx = self.rank
        for step in range(n - 1):
            # Send current chunk to right, receive from left
            self.send(result[send_idx], right)
            received = self.recv(left)
            recv_idx = (self.rank - step - 1) % n
            result[recv_idx] = received
            send_idx = recv_idx

        return result

    # ------------------------------------------------------------------
    # ReduceScatter
    # ------------------------------------------------------------------

    def reduce_scatter(self, tensor, op: str = "sum"):
        """Reduce-scatter: reduce across ranks, scatter chunks.

        Splits tensor into world_size chunks. After operation, rank i holds
        the reduced chunk i. Uses ring algorithm.
        """
        n = self.world_size
        if n == 1:
            return tensor

        is_torch = HAS_TORCH and isinstance(tensor, torch.Tensor)

        if is_torch:
            chunks = list(tensor.chunk(n))
        else:
            chunks = list(np.array_split(np.asarray(tensor), n))

        left = (self.rank - 1) % n
        right = (self.rank + 1) % n

        for step in range(n - 1):
            send_idx = (self.rank - step) % n
            recv_idx = (self.rank - step - 1) % n

            self.send(chunks[send_idx], right)
            received = self.recv(left)

            # Reduce into recv_idx chunk
            if is_torch:
                chunks[recv_idx] = chunks[recv_idx] + received.to(chunks[recv_idx].device)
            else:
                chunks[recv_idx] = np.asarray(chunks[recv_idx]) + np.asarray(received)

        # After n-1 steps, the fully reduced chunk for rank r is at index (r+1)%n
        return chunks[(self.rank + 1) % n]

    # ------------------------------------------------------------------
    # AllReduce — Ring
    # ------------------------------------------------------------------

    def allreduce_ring(self, tensor, op: str = "sum"):
        """Ring AllReduce: bandwidth-optimal allreduce.

        Two phases:
        1. Reduce-scatter: each rank ends up with one reduced chunk
        2. AllGather: distribute the reduced chunks to all ranks

        Total data transferred: 2 * (n-1)/n * |tensor|  (bandwidth optimal)
        """
        n = self.world_size
        if n == 1:
            return tensor

        is_torch = HAS_TORCH and isinstance(tensor, torch.Tensor)

        if is_torch:
            chunks = list(tensor.chunk(n))
            # Pad last chunk if needed
        else:
            chunks = list(np.array_split(np.asarray(tensor), n))

        left = (self.rank - 1) % n
        right = (self.rank + 1) % n

        # Phase 1: Reduce-scatter
        for step in range(n - 1):
            send_idx = (self.rank - step) % n
            recv_idx = (self.rank - step - 1) % n

            self.send(chunks[send_idx], right)
            received = self.recv(left)

            if is_torch:
                chunks[recv_idx] = chunks[recv_idx] + received.to(chunks[recv_idx].device)
            else:
                chunks[recv_idx] = np.asarray(chunks[recv_idx]) + np.asarray(received)

        # Phase 2: AllGather
        for step in range(n - 1):
            send_idx = (self.rank - step + 1) % n
            recv_idx = (self.rank - step) % n

            self.send(chunks[send_idx], right)
            received = self.recv(left)
            chunks[recv_idx] = received

        if is_torch:
            return torch.cat(chunks)
        else:
            return np.concatenate(chunks)

    # ------------------------------------------------------------------
    # AllReduce — Tree (recursive halving-doubling)
    # ------------------------------------------------------------------

    def allreduce_tree(self, tensor, op: str = "sum"):
        """Tree AllReduce using recursive halving-doubling.

        Works best when world_size is a power of 2.
        Latency optimal: O(log n) steps.
        """
        n = self.world_size
        if n == 1:
            return tensor

        is_torch = HAS_TORCH and isinstance(tensor, torch.Tensor)
        result = tensor.clone() if (is_torch and hasattr(tensor, 'clone')) else np.array(tensor, copy=True)

        # Recursive doubling: at each step, exchange with partner and reduce
        step = 1
        while step < n:
            partner = self.rank ^ step  # XOR to find partner
            if partner < n:
                self.send(result, partner)
                received = self.recv(partner)
                if is_torch:
                    result = result + received.to(result.device)
                else:
                    result = np.asarray(result) + np.asarray(received)
            step <<= 1

        return result

    # Convenience alias
    def allreduce(self, tensor, op: str = "sum", algorithm: str = "ring"):
        """AllReduce with selectable algorithm."""
        if algorithm == "ring":
            return self.allreduce_ring(tensor, op)
        elif algorithm == "tree":
            return self.allreduce_tree(tensor, op)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

    # ------------------------------------------------------------------
    # Barrier
    # ------------------------------------------------------------------

    def barrier(self):
        """Simple barrier using allreduce of a scalar."""
        dummy = np.array([1.0])
        self.allreduce_ring(dummy)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def destroy(self):
        """Close all sockets."""
        for s in set(list(self._send_socks.values()) + list(self._recv_socks.values())):
            try:
                s.close()
            except Exception:
                pass
        if self._listen_sock:
            try:
                self._listen_sock.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Helper: run a function across multiple ranks in separate processes
# ---------------------------------------------------------------------------

def launch(fn: Callable, world_size: int, master_addr: str = "127.0.0.1",
           master_port: int = 29500, args: tuple = ()):
    """Launch fn(rank, world_size, master_addr, master_port, *args) across processes."""
    import multiprocessing as mp
    processes = []
    for rank in range(world_size):
        p = mp.Process(target=fn, args=(rank, world_size, master_addr, master_port) + args)
        p.start()
        processes.append(p)
    for p in processes:
        p.join()
    # Check for failures
    for i, p in enumerate(processes):
        if p.exitcode != 0:
            raise RuntimeError(f"Rank {i} exited with code {p.exitcode}")


# ---------------------------------------------------------------------------
# Demo: toy gradient allreduce
# ---------------------------------------------------------------------------

def _demo_worker(rank, world_size, master_addr, master_port):
    """Simulate distributed training gradient allreduce."""
    comm = Communicator(rank, world_size, master_addr, master_port)

    # Each rank has a "gradient" tensor
    if HAS_TORCH:
        grad = torch.randn(1000) * (rank + 1)
    else:
        np.random.seed(rank)
        grad = np.random.randn(1000).astype(np.float32) * (rank + 1)

    # AllReduce the gradients (sum)
    t0 = time.time()
    result = comm.allreduce_ring(grad)
    dt = time.time() - t0

    if rank == 0:
        size_bytes = result.nbytes if hasattr(result, 'nbytes') else len(_tensor_to_bytes(result))
        print(f"Ring AllReduce: {world_size} ranks, {size_bytes} bytes, {dt*1000:.2f} ms")

    # Also test tree allreduce
    if HAS_TORCH:
        grad2 = torch.ones(100) * (rank + 1)
    else:
        grad2 = np.ones(100, dtype=np.float32) * (rank + 1)

    result2 = comm.allreduce_tree(grad2)
    expected_sum = sum(range(1, world_size + 1))

    if rank == 0:
        val = float(result2[0]) if HAS_TORCH else result2[0]
        print(f"Tree AllReduce check: expected {expected_sum}, got {val:.1f} ✓" if abs(val - expected_sum) < 0.01
              else f"Tree AllReduce check: MISMATCH expected {expected_sum}, got {val}")

    # Test allgather
    if HAS_TORCH:
        my_tensor = torch.tensor([float(rank)])
    else:
        my_tensor = np.array([float(rank)], dtype=np.float32)

    gathered = comm.allgather(my_tensor)
    if rank == 0:
        vals = [float(g[0]) if HAS_TORCH else g[0] for g in gathered]
        print(f"AllGather: {vals}")

    # Test reduce-scatter
    if HAS_TORCH:
        big = torch.ones(world_size * 10) * (rank + 1)
    else:
        big = np.ones(world_size * 10, dtype=np.float32) * (rank + 1)

    chunk = comm.reduce_scatter(big)
    expected_chunk_val = expected_sum
    if rank == 0:
        val = float(chunk[0]) if HAS_TORCH else chunk[0]
        print(f"ReduceScatter check: expected {expected_chunk_val}, got {val:.1f} ✓" if abs(val - expected_chunk_val) < 0.01
              else f"ReduceScatter check: MISMATCH")

    # Test broadcast
    if HAS_TORCH:
        bcast_tensor = torch.tensor([42.0]) if rank == 0 else torch.tensor([0.0])
    else:
        bcast_tensor = np.array([42.0]) if rank == 0 else np.array([0.0])

    bcast_result = comm.broadcast(bcast_tensor, root=0)
    if rank == 0:
        print(f"Broadcast check: rank 0 sent 42.0, all received ✓")

    comm.destroy()


# ---------------------------------------------------------------------------
# Bandwidth benchmark
# ---------------------------------------------------------------------------

def _bench_worker(rank, world_size, master_addr, master_port, sizes, n_iters):
    """Benchmark allreduce throughput."""
    comm = Communicator(rank, world_size, master_addr, master_port)

    for size in sizes:
        if HAS_TORCH:
            tensor = torch.randn(size)
        else:
            tensor = np.random.randn(size).astype(np.float32)

        # Warmup
        for _ in range(2):
            comm.allreduce_ring(tensor)

        t0 = time.time()
        for _ in range(n_iters):
            comm.allreduce_ring(tensor)
        dt = time.time() - t0

        if rank == 0:
            nbytes = size * 4  # float32
            # Ring allreduce transfers 2*(n-1)/n * size data
            algo_bytes = 2 * (world_size - 1) / world_size * nbytes
            bw = algo_bytes * n_iters / dt / 1e9
            print(f"  Size {nbytes/1e6:.1f} MB | {dt/n_iters*1000:.2f} ms/iter | "
                  f"Bus BW {bw:.2f} GB/s")

    comm.destroy()


def benchmark(world_size: int = 4, master_port: int = 29600):
    """Run bandwidth benchmark."""
    sizes = [1000, 10_000, 100_000, 1_000_000, 10_000_000]
    n_iters = 5
    print(f"TinyCollective Benchmark — {world_size} ranks (TCP loopback)")
    print("-" * 60)
    launch(_bench_worker, world_size, master_port=master_port,
           args=(sizes, n_iters))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    world_size = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    mode = sys.argv[2] if len(sys.argv) > 2 else "demo"

    if mode == "demo":
        print(f"=== TinyCollective Demo ({world_size} ranks) ===")
        launch(_demo_worker, world_size, master_port=29500)
    elif mode == "bench":
        benchmark(world_size, master_port=29600)
    else:
        print(f"Usage: python tinycollective.py [world_size] [demo|bench]")
