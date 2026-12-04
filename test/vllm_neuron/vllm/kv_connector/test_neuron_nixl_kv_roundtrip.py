# SPDX-License-Identifier: Apache-2.0
"""Byte-level KV round-trip unit test for NeuronNixlConnectorWorker (CPU, no HW).

Idea (per the "phony prefill -> connector -> phony decode" plan): drive the REAL
connector registration + read path, but replace the two lowest NIXL primitives
(`prep_xfer_dlist`, `make_prepped_xfer`) with a fake that performs the ACTUAL byte
copy implied by the descriptor `(addr, len)` lists and the region-major desc-id
pairing the connector itself computes. Back every engine's KV with a REAL CPU
tensor and resolve `(addr, len)` back to the owning tensor via an address registry,
so `make_prepped_xfer("READ", ...)` memcpys producer bytes into the consumer buffer.

Then a "phony prefill" writes a deterministic per-(region, block, byte) pattern into
the producer KV, we run the transfer, and assert the consumer's target blocks hold
the producer's bytes EXACTLY.

Scope + honest limitation: this validates the connector's DESCRIPTOR ARITHMETIC
(region addresses, block_len, `_build_fa_local`/`_compute_desc_ids`, read-path
pairing) end to end. It does NOT exercise real NIXL RDMA — a bug strictly inside the
runtime/RDMA layer (below `make_prepped_xfer`) is out of reach here. It DOES catch
any mismatch in what the connector tells NIXL to move.

Validation methodology (mirrors the reviewer's guidance): first prove the harness on
the KNOWN-GOOD standard per-layer (non-GK, non-stacked) registration; only then apply
the same harness to the GK stacked per-buffer registration.
"""

import numpy as np
import torch
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock


# ── Address registry + byte-moving fake NIXL wrapper ────────────────────────


class _AddrSpace:
    """Maps a device byte address range to a real CPU tensor, so descriptor
    `(addr, len)` tuples can be resolved to actual bytes and copied."""

    def __init__(self):
        # list of (base_addr, nbytes, tensor) — tensors kept alive here.
        self._regions = []

    def register_tensor(self, t: torch.Tensor):
        base = t.data_ptr()
        nbytes = t.numel() * t.element_size()
        self._regions.append((base, nbytes, t))
        return base

    def _flat_bytes(self, t: torch.Tensor) -> np.ndarray:
        # uint8 view of the tensor's storage, contiguous.
        return t.reshape(-1).contiguous().view(torch.uint8).numpy()

    def read(self, addr: int, length: int) -> bytes:
        for base, nbytes, t in self._regions:
            if base <= addr < base + nbytes:
                off = addr - base
                assert off + length <= nbytes, (
                    f"read {addr:#x}+{length} overruns region {base:#x}+{nbytes}"
                )
                return bytes(self._flat_bytes(t)[off : off + length])
        raise AssertionError(f"read addr {addr:#x} not in any registered region")

    def write(self, addr: int, data: bytes):
        for base, nbytes, t in self._regions:
            if base <= addr < base + nbytes:
                off = addr - base
                assert off + len(data) <= nbytes, (
                    f"write {addr:#x}+{len(data)} overruns region {base:#x}+{nbytes}"
                )
                buf = self._flat_bytes(t)
                buf[off : off + len(data)] = np.frombuffer(data, dtype=np.uint8)
                # numpy view shares storage with the tensor, so t is updated.
                return
        raise AssertionError(f"write addr {addr:#x} not in any registered region")


class _FakeNixlWrapper:
    """Fake NIXL that honors the connector's own descriptor lists and performs
    the real byte copy for a READ transfer.

    prep_xfer_dlist(agent, descs) -> stores `descs` (list of (addr,len,dev)),
        returns an integer handle indexing into self._dlists.
    make_prepped_xfer("READ", local_h, local_ids, remote_h, remote_ids) ->
        for each i: copy addrspace[remote_dlist[remote_ids[i]]] into
        addrspace[local_dlist[local_ids[i]]] (len taken from the LOCAL desc).
    """

    def __init__(self, addrspace: _AddrSpace):
        self.addr = addrspace
        self._dlists = {}  # handle -> list[(addr,len,dev)]
        self._next = [1]
        self.reg_descs = []  # registered (addr,len,dev,"") tuples
        self.transfers = []  # completed transfer handles

    # -- registration --
    def get_reg_descs(self, caches_data, mem_type):
        return caches_data  # passthrough; connector passes list of (addr,size,dev,"")

    def register_memory(self, descs, backends=None):
        self.reg_descs.extend(descs)

    def get_agent_metadata(self):
        return b"fake_agent_metadata"

    def add_remote_agent(self, meta_bytes):
        return "remote_agent"

    # -- descriptor lists --
    def get_xfer_descs(self, blocks_data, mem_type):
        # blocks_data is a list of (addr, len, dev); return it verbatim, the
        # connector hands it straight to prep_xfer_dlist.
        return list(blocks_data)

    def prep_xfer_dlist(self, agent, descs):
        h = self._next[0]
        self._next[0] += 1
        self._dlists[h] = list(descs)
        return h

    # -- the actual transfer --
    def make_prepped_xfer(
        self, op, local_h, local_ids, remote_h, remote_ids, notif_msg=None
    ):
        assert op == "READ", op
        local = self._dlists[local_h]
        remote = self._dlists[remote_h]
        assert len(local_ids) == len(remote_ids), (
            f"desc-id count mismatch: local {len(local_ids)} remote {len(remote_ids)}"
        )
        for li, ri in zip(local_ids, remote_ids):
            l_addr, l_len, _ = local[li]
            r_addr, r_len, _ = remote[ri]
            n = min(l_len, r_len)
            data = self.addr.read(r_addr, n)
            self.addr.write(l_addr, data)
        h = self._next[0]
        self._next[0] += 1
        self.transfers.append(h)
        return h

    def transfer(self, handle):
        return "DONE"

    def check_xfer_state(self, handle):
        return "DONE"

    def get_xfer_telemetry(self, handle):
        return {}

    def release_xfer_handle(self, handle):
        pass

    def send_notif(self, agent, notif_msg=None):
        pass


# ── Config ──────────────────────────────────────────────────────────────────

# Small but faithful to the target-config SHAPE (HMA off => 1 KV-cache group,
# group_size buffers = layers; block-major HND; head_ratio=1 match path).
NUM_LAYERS = 4  # == group_size (HMA off: one buffer per layer)
NUM_BLOCKS = 8
BLOCK = 128  # target-config block size
KV = 1  # kv heads per rank
D = 64  # head dim
DTYPE = torch.int8  # 1 byte/elem, like fp8 on the wire (byte-exact, no NaN)

# Per-buffer, per-block bytes = KV * BLOCK * D * 1 == 8192 (matches target config)
BLOCK_BYTES = KV * BLOCK * D


def _fill_pattern(t: torch.Tensor, region_seed: int):
    """Deterministic per-(region, element) byte pattern, exact in int8.

    Value at flat index i = ((region_seed * 131 + i) % 251) - 125  -> int8 range,
    distinct across regions and positions so a wrong region/block/offset is visible.
    """
    n = t.numel()
    idx = torch.arange(n, dtype=torch.int64)
    vals = ((region_seed * 131 + idx) % 251) - 125
    t.reshape(-1).copy_(vals.to(t.dtype))


def _build_roundtrip_worker(addrspace, kv_caches, gk_decode):
    """Build a NeuronNixlConnectorWorker (consumer/decode) with REAL tensors and
    the byte-moving fake NIXL wrapper, then run the REAL registration path.

    kv_caches: dict[layer_name -> per-layer view] as the runner hands to
    register_kv_caches. For stacked GK it is `kv_stack[:, i]` views; for per-layer
    it is separate `[2, nb, kv, block, d]` tensors.
    """
    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology

    w = object.__new__(NeuronNixlConnectorWorker)
    w.tp_rank = 0
    w.world_size = 1
    w.block_size = BLOCK
    w.engine_id = "decode-0"
    w.device_id = 0
    w.use_mla = False
    w._has_mamba = False
    w.num_blocks = NUM_BLOCKS
    w.backend_name = "neuron"
    w.kv_cache_layout = "HND"
    w.nixl_memory_type = "DRAM"
    w.nixl_backends = ["UCX"]
    w.use_host_buffer = False
    w.kv_buffer_device = "cpu"
    w.pp_size = 1
    w._mamba_ssm_size = None
    w.block_len_per_layer = []
    w.block_stride_per_layer = []
    w._region_is_mla = []
    w._registered_descs = []
    w.src_xfer_handles_by_block_size = {}
    w.src_xfer_handles_by_tp_ratio = {}
    w.src_blocks_data = None
    w.dst_num_blocks = {}
    # vLLM 0.30 base __init__ state (#53780) read by _read_blocks.
    w.dst_region_num_blocks = {}
    w.dst_region_group_ids = {}
    w.dst_uses_region_group_mapping = {}
    w.dst_region_mem_types = {}
    # Base __init__ state: empty = region-index routing.
    w.region_members = []
    w._transfer_layer_names = ()
    w._transfer_layer_region_indices = ()
    w._transfer_layer_group_ids = ()
    w._engine_last_active = {}
    # Base __init__ state the read-path guards read.
    w._invalid_remote_engines = set()
    w._recv_failures = set()
    w.dst_xfer_side_handles = defaultdict(dict)
    w.kv_caches_base_addr = defaultdict(dict)
    w._remote_dcp = {}
    w._head_ratio = {}
    w._remote_prefill_bs = {}
    w._remote_tp_size = {}
    w._inverse_handle_cache = {}
    w._local_dcp_size = 1
    w._local_dcp_rank = 0
    w._physical_blocks_per_logical_kv_block = 1
    w._logical_num_blocks = NUM_BLOCKS
    w._recving_transfers = defaultdict(list)
    # The bypassed base __init__ sets these; the real read path reads them.
    w._recving_metadata = {}
    w._is_hma_required = False
    # _producer_fanin is the backing dict for the _producer_fanin_map() method.
    # __init__ sets it. Restore it here, because this fixture bypasses __init__.
    w._producer_fanin = {}

    w.vllm_config = MagicMock()
    w.vllm_config.additional_config = {"neuron_config": {"gk_decode": gk_decode}}
    w.vllm_config.model_config.get_total_num_kv_heads.return_value = KV
    w.vllm_config.parallel_config.decode_context_parallel_size = 1
    w.model_config = w.vllm_config.model_config
    w.kv_transfer_config = MagicMock()
    w.kv_transfer_config.kv_role = "kv_consumer"
    w.enforce_compat_hash = False

    # Register every KV tensor's storage in the address space so descriptor
    # (addr,len) tuples resolve to real bytes.
    for v in kv_caches.values():
        # v may be a [2,...] view or a [k,v] list; register the underlying storage
        if isinstance(v, (list, tuple)):
            for half in v:
                addrspace.register_tensor(half)
        else:
            addrspace.register_tensor(v[0])
            addrspace.register_tensor(v[1])

    w.nixl_wrapper = _FakeNixlWrapper(addrspace)

    class _FakeHNDAttnBackend:
        @staticmethod
        def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size):
            # One K (or V) slab, blocks-first HND -- mirrors the real Neuron
            # backend contract the TransferTopology layout probe validates.
            return (num_blocks, num_kv_heads, block_size, head_size)

        @staticmethod
        def get_name():
            return "FAKE_HND"

    w.attn_backends = [_FakeHNDAttnBackend]

    # The bypassed base __init__ sets these; add_remote_agent and the read path
    # use them. tensor_shape=None keeps __post_init__ off the cross-layer path.
    w.tp_mappings = {}
    w.transfer_topo = TransferTopology(
        tp_rank=0,
        tp_size=1,
        block_size=BLOCK,
        engine_id="decode-0",
        is_mla=False,
        is_mamba=False,
        total_num_kv_heads=KV,
        attn_backends=[_FakeHNDAttnBackend],
        tensor_shape=None,
    )

    w.kv_cache_config = MagicMock()
    w.kv_cache_config.kv_cache_tensors = [MagicMock() for _ in range(NUM_LAYERS)]
    w.kv_cache_config.kv_cache_groups = [MagicMock()]
    w.kv_cache_config.kv_cache_groups[0].kv_cache_spec = MagicMock()
    w.kv_cache_config.kv_cache_groups[0].kv_cache_spec.__class__ = type(
        "FakeSpec", (), {}
    )
    # 0.29 sizes the read-path group check against transfer_groups. Left unset it
    # would be a MagicMock auto-attr whose len() is 0, failing the check silently;
    # every group here participates in transfer.
    w.kv_cache_config.transfer_groups = tuple(w.kv_cache_config.kv_cache_groups)
    # The base read branches on dcp_size; the base __init__ that sets it is skipped
    # here. 1 == DCP inactive, which is what this non-DCP round trip exercises.
    w.dcp_size = 1
    return w


def _register(worker, kv_caches, real_local_handler=False):
    """Run the REAL registration path (register_kv_caches) and return the
    registered (region_base_addr, block_len) list, in registration order.

    real_local_handler=False stubs register_local_xfer_handler (region-only tests).
    real_local_handler=True runs it for real (builds the local xfer dlist via
    _build_fa_local through the fake wrapper — needed for the real read path)."""
    from unittest.mock import patch

    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )

    # Per-layer specs: register_kv_caches reads page_size_bytes (K+V bytes per
    # block) for each layer named in the kv_caches dict.
    worker._layer_specs = {
        name: SimpleNamespace(page_size_bytes=2 * BLOCK_BYTES) for name in kv_caches
    }

    patches = [
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata."
            "compute_nixl_compatibility_hash",
            return_value="test_hash",
        ),
        patch("msgspec.msgpack.Encoder"),
    ]
    if not real_local_handler:
        patches.append(
            patch.object(
                NeuronNixlConnectorWorker,
                "register_local_xfer_handler",
                return_value=(1, []),
            )
        )
    import contextlib

    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        NeuronNixlConnectorWorker.register_kv_caches(worker, kv_caches)

    bases = worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank]
    return list(zip(bases, worker.block_len_per_layer))


def _region_major_transfer(fake, prod_regions, cons_regions, prod_blk, cons_blk):
    """Move ONE logical block for ALL regions, prod block `prod_blk` -> cons block
    `cons_blk`, using the connector's OWN registered region bases + block_len and
    the region-major desc contract (`addr = region_base + block*block_len`) that
    `_compute_desc_ids` implements for the head_ratio=1 / DCP=1 match path.

    prod_regions / cons_regions: list of (base_addr, block_len), registration order.
    """
    assert len(prod_regions) == len(cons_regions), "P/D region count mismatch"
    for (p_base, p_len), (c_base, c_len) in zip(prod_regions, cons_regions):
        assert p_len == c_len, f"region block_len mismatch {p_len} != {c_len}"
        src = p_base + prod_blk * p_len
        dst = c_base + cons_blk * c_len
        data = fake.addr.read(src, p_len)
        fake.addr.write(dst, data)


# ── KV builders (producer/consumer, per-layer vs stacked) ───────────────────


def _make_perlayer_kv(seed_offset=0):
    """Separate per-layer storages (the KNOWN-GOOD non-stacked layout): each layer
    gets its own [2, nb, kv, block, d] tensor. Returns (kv_caches, tensors)."""
    kv = {}
    for i in range(NUM_LAYERS):
        t = torch.zeros(2, NUM_BLOCKS, KV, BLOCK, D, dtype=DTYPE)
        # distinct pattern per (layer, K/V half) so wrong-region lands are visible
        _fill_pattern(t[0], region_seed=seed_offset + 2 * i)  # K
        _fill_pattern(t[1], region_seed=seed_offset + 2 * i + 1)  # V
        kv[f"layers.{i}.self_attn"] = t
    return kv


def _make_stacked_kv(seed_offset=0):
    """ONE contiguous kv_stack [2, group, nb, kv, block, d]; per-layer views
    kv_stack[:, i] (the GK target layout). Returns kv_caches keyed like the runner."""
    kv_stack = torch.zeros(2, NUM_LAYERS, NUM_BLOCKS, KV, BLOCK, D, dtype=DTYPE)
    # Fill each per-buffer K/V half with a distinct pattern.
    for i in range(NUM_LAYERS):
        _fill_pattern(kv_stack[0, i], region_seed=seed_offset + 2 * i)  # K buf i
        _fill_pattern(kv_stack[1, i], region_seed=seed_offset + 2 * i + 1)  # V buf i
    kv = {f"layers.{i}.self_attn": kv_stack[:, i] for i in range(NUM_LAYERS)}
    return kv, kv_stack


def _cons_block_bytes(cons_regions, fake, blk):
    """Read consumer block `blk` across all regions -> concatenated bytes."""
    out = b""
    for base, blen in cons_regions:
        out += fake.addr.read(base + blk * blen, blen)
    return out


def _prod_block_bytes(prod_regions, fake, blk):
    out = b""
    for base, blen in prod_regions:
        out += fake.addr.read(base + blk * blen, blen)
    return out


# ── Tests ───────────────────────────────────────────────────────────────────


class TestKvRoundTrip:
    """Byte-level KV round-trip through the REAL per-buffer registration.

    Step 1 (harness validation): SEPARATE per-layer storages (known-good layout).
    Step 2 (target): ONE stacked storage (GK layout). Both must reconstruct a
    block's bytes exactly on the consumer.
    """

    def test_perlayer_separate_storage_roundtrip(self):
        """KNOWN-GOOD baseline: per-layer separate storages. Validates the harness
        + the region-major transfer reconstructs a block on the consumer."""
        addr = _AddrSpace()
        prod_kv = _make_perlayer_kv(seed_offset=0)
        cons_kv = _make_perlayer_kv(seed_offset=0)  # same pattern; consumer starts
        # zero out consumer so we can prove bytes ARRIVED (not pre-existing).
        for v in cons_kv.values():
            v.zero_()

        prod_w = _build_roundtrip_worker(addr, prod_kv, gk_decode=True)
        cons_w = _build_roundtrip_worker(addr, cons_kv, gk_decode=True)
        prod_regions = _register(prod_w, prod_kv)
        cons_regions = _register(cons_w, cons_kv)

        # 2*NUM_LAYERS regions (K+V per layer), block_len == one block's bytes.
        assert len(cons_regions) == 2 * NUM_LAYERS
        assert {bl for _, bl in cons_regions} == {BLOCK_BYTES}

        fake = cons_w.nixl_wrapper  # shares addrspace with prod
        # Producer holds prompt at block 3; decode reads it into block 5.
        PROD_BLK, CONS_BLK = 3, 5
        assert _cons_block_bytes(cons_regions, fake, CONS_BLK) == b"\x00" * (
            BLOCK_BYTES * 2 * NUM_LAYERS
        ), "consumer block must start empty"

        _region_major_transfer(fake, prod_regions, cons_regions, PROD_BLK, CONS_BLK)

        got = _cons_block_bytes(cons_regions, fake, CONS_BLK)
        want = _prod_block_bytes(prod_regions, fake, PROD_BLK)
        assert got == want, "per-layer: consumer block != producer block after xfer"
        # And an untouched consumer block stays empty (no spillover).
        assert _cons_block_bytes(cons_regions, fake, CONS_BLK + 1) == b"\x00" * (
            BLOCK_BYTES * 2 * NUM_LAYERS
        ), "per-layer: transfer must not touch other blocks"

    def test_stacked_storage_roundtrip(self):
        """TARGET: one stacked kv_stack storage, 72-style per-buffer regions.
        Must reconstruct a block on the consumer exactly like the per-layer case."""
        addr = _AddrSpace()
        prod_kv, _prod_stack = _make_stacked_kv(seed_offset=0)
        cons_kv, cons_stack = _make_stacked_kv(seed_offset=0)
        cons_stack.zero_()  # consumer starts empty

        prod_w = _build_roundtrip_worker(addr, prod_kv, gk_decode=True)
        cons_w = _build_roundtrip_worker(addr, cons_kv, gk_decode=True)
        prod_regions = _register(prod_w, prod_kv)
        cons_regions = _register(cons_w, cons_kv)

        assert len(cons_regions) == 2 * NUM_LAYERS
        assert {bl for _, bl in cons_regions} == {BLOCK_BYTES}

        fake = cons_w.nixl_wrapper
        PROD_BLK, CONS_BLK = 3, 5
        _region_major_transfer(fake, prod_regions, cons_regions, PROD_BLK, CONS_BLK)

        # Read back through the kernel-visible view: kv_stack[:, i][half][CONS_BLK]
        # must equal the producer's block PROD_BLK for every buffer & half.
        for i in range(NUM_LAYERS):
            for half in (0, 1):
                got = cons_stack[half, i, CONS_BLK]
                want = _prod_stack[half, i, PROD_BLK]
                assert torch.equal(got, want), (
                    f"stacked: buffer {i} half {half} block mismatch after xfer"
                )
        # No spillover into a neighboring block of the same storage.
        for i in range(NUM_LAYERS):
            for half in (0, 1):
                assert torch.count_nonzero(cons_stack[half, i, CONS_BLK + 1]) == 0, (
                    f"stacked: buffer {i} half {half} block {CONS_BLK + 1} "
                    "should be untouched"
                )


# ── Real read-path helpers (drive _read_blocks_for_req with REAL block IDs) ──


@dataclass
class _RemoteMeta:
    engine_id: str = "pfx"
    request_id: str = "req-1"
    block_ids: list = field(default_factory=list)


@dataclass
class _ReadMeta:
    remote: _RemoteMeta = field(default_factory=_RemoteMeta)
    local_physical_block_ids: list = field(default_factory=list)
    awaiting_kvs: bool = True


def _run_real_readpath(cons_w, prod_regions, remote_block_ids, local_block_ids):
    """Drive the REAL _read_blocks_for_req -> _read_blocks with the given block IDs,
    after a REAL handshake (add_remote_agent) that registers the producer's regions
    as the remote agent. Bytes move through the fake wrapper. head_ratio=1, DCP=1,
    P_TP=D_TP=1 (the target-config match path)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )
    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )

    p_bases = [b for b, _ in prod_regions]
    p_block_len = prod_regions[0][1]
    meta = NixlAgentMetadata(
        engine_id="pfx",
        agent_metadata=b"fake_agent_metadata",
        kv_caches_base_addr=p_bases,
        device_id=0,
        num_blocks=NUM_BLOCKS,
        block_lens=[p_block_len] * len(p_bases),
        block_strides=[p_block_len] * len(p_bases),
        kv_cache_layout="LBNHC",
        block_size=BLOCK,
        ssm_sizes=(0, 0),
        attn_backend_name="neuron",
        physical_blocks_per_logical_kv_block=1,
        dcp_size=1,
    )
    # REAL handshake: registers remote agent + builds remote xfer dlist (through
    # the fake wrapper) via _register_remote_descs.
    NeuronNixlConnectorWorker.add_remote_agent(
        cons_w, meta, remote_tp_rank=0, remote_tp_size=1
    )
    # Publish the remote agent dict the way the base does post-handshake, so
    # _read_blocks can resolve the agent name for notif.
    cons_w._remote_agents = defaultdict(dict)
    cons_w._remote_agents["pfx"][0] = "remote_agent"

    read_meta = _ReadMeta(
        remote=_RemoteMeta(engine_id="pfx", block_ids=remote_block_ids),
        local_physical_block_ids=local_block_ids,
    )
    NeuronNixlConnectorWorker._read_blocks_for_req(cons_w, "req-1", read_meta)


class TestKvRoundTripRealReadPath:
    """Drive the REAL _read_blocks_for_req/_read_blocks (block-ID -> desc-id
    mapping + transfer) with the REAL scheduler block IDs observed in the runs
    (remote=[[1]] local=[[1]]), byte-mover underneath. Asserts the KV lands at the
    physical block the decode block_table points at (invariant #4: write target ==
    kernel-read target).

    Step 1: per-layer separate storages (harness validation).
    Step 2: stacked storage (GK target)."""

    def _run(self, make_kv_fn, stacked):
        addr = _AddrSpace()
        if stacked:
            prod_kv, _prod_stack = make_kv_fn(seed_offset=0)
            cons_kv, cons_stack = make_kv_fn(seed_offset=0)
            cons_stack.zero_()
        else:
            prod_kv = make_kv_fn(seed_offset=0)
            cons_kv = make_kv_fn(seed_offset=0)
            for v in cons_kv.values():
                v.zero_()
            _prod_stack = cons_stack = None

        prod_w = _build_roundtrip_worker(addr, prod_kv, gk_decode=True)
        cons_w = _build_roundtrip_worker(addr, cons_kv, gk_decode=True)
        prod_regions = _register(prod_w, prod_kv)  # producer regions -> addrspace
        cons_regions = _register(cons_w, cons_kv, real_local_handler=True)

        fake = cons_w.nixl_wrapper
        # REAL scheduler block IDs from the target-config runs: read remote
        # physical block 1 -> write local physical block 1 (one group, HMA off).
        REMOTE_BLK, LOCAL_BLK = 1, 1
        _run_real_readpath(cons_w, prod_regions, [[REMOTE_BLK]], [[LOCAL_BLK]])

        # Assert the consumer's LOCAL_BLK now equals the producer's REMOTE_BLK,
        # region-by-region (this is what the decode kernel reads via block_table).
        want = _prod_block_bytes(prod_regions, fake, REMOTE_BLK)
        got = _cons_block_bytes(cons_regions, fake, LOCAL_BLK)
        return got, want, cons_regions, fake

    def test_perlayer_real_readpath(self):
        got, want, cons_regions, fake = self._run(_make_perlayer_kv, stacked=False)
        assert got == want, (
            "per-layer real read path: consumer block 1 != producer block 1"
        )
        # sanity: producer block 1 is non-empty (we actually moved data)
        assert any(b != 0 for b in want), "producer block 1 unexpectedly empty"

    def test_stacked_real_readpath(self):
        got, want, cons_regions, fake = self._run(_make_stacked_kv, stacked=True)
        assert got == want, (
            "stacked real read path: consumer block 1 != producer block 1 "
            "(block-ID -> desc-id mapping delivered wrong bytes)"
        )
        assert any(b != 0 for b in want), "producer block 1 unexpectedly empty"


def _make_hybrid_pooled_kv(seed_offset=0):
    """Gemma4-style hybrid pool: each pooled buffer is viewed by an SWA layer as
    (2, nb, kv, 2 * BLOCK, D // 2) and by a global layer as (2, nb, kv, BLOCK, D).
    One page holds 2 * BLOCK SWA tokens or BLOCK global tokens, in equal bytes."""
    kv, buffers = {}, []
    for i in range(NUM_LAYERS // 2):
        t = torch.zeros(2, NUM_BLOCKS, KV, BLOCK, D, dtype=DTYPE)
        _fill_pattern(t[0], region_seed=seed_offset + 2 * i)
        _fill_pattern(t[1], region_seed=seed_offset + 2 * i + 1)
        kv[f"layers.{2 * i}.self_attn"] = t.view(2, NUM_BLOCKS, KV, 2 * BLOCK, D // 2)
        kv[f"layers.{2 * i + 1}.self_attn"] = t
        buffers.append(t)
    return kv, buffers


class TestKvRoundTripMixedGroupBlockSizes:
    """Two KV-cache groups with different block sizes (SWA 2 * BLOCK, global
    BLOCK) on one pooled buffer. Each group sends its own block ids, and each
    must land at its local block in every region."""

    def _worker(self, addr, kv):
        w = _build_roundtrip_worker(addr, kv, gk_decode=False)
        groups = []
        for bs in (2 * BLOCK, BLOCK):
            g = MagicMock()
            g.kv_cache_spec = SimpleNamespace(block_size=bs)
            groups.append(g)
        w.kv_cache_config.kv_cache_groups = groups
        w.kv_cache_config.transfer_groups = tuple(groups)
        w.kv_cache_config.kv_cache_tensors = [MagicMock() for _ in range(NUM_LAYERS)]
        return w

    def test_both_groups_round_trip(self):
        addr = _AddrSpace()
        prod_kv, _ = _make_hybrid_pooled_kv(seed_offset=0)
        cons_kv, cons_bufs = _make_hybrid_pooled_kv(seed_offset=0)
        for t in cons_bufs:
            t.zero_()
        prod_w = self._worker(addr, prod_kv)
        cons_w = self._worker(addr, cons_kv)
        prod_regions = _register(prod_w, prod_kv)
        cons_regions = _register(cons_w, cons_kv, real_local_handler=True)
        assert cons_w._group_block_sizes == [BLOCK, 2 * BLOCK]
        # One K and one V region for each pooled buffer: the second view of a
        # buffer is not registered again.
        assert len(cons_regions) == 2 * (NUM_LAYERS // 2)

        # Group 0 (SWA) reads remote block 1 into local block 2; group 1
        # (global) reads remote block 3 into local block 5.
        _run_real_readpath(cons_w, prod_regions, [[1], [3]], [[2], [5]])
        fake = cons_w.nixl_wrapper
        for remote, local in ((1, 2), (3, 5)):
            want = _prod_block_bytes(prod_regions, fake, remote)
            got = _cons_block_bytes(cons_regions, fake, local)
            assert any(b != 0 for b in want)
            assert got == want, f"remote block {remote} did not land at {local}"
        # A block that no group named stays empty.
        assert not any(_cons_block_bytes(cons_regions, fake, 0))
