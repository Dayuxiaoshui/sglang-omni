# SPDX-License-Identifier: Apache-2.0
"""Host shared-memory relay.

This is the host-memory transport: it carries CPU tensors between same-node
processes. GPU-to-GPU edges go through the cuda_ipc relay (NVLink), so the
transport router only selects shm for host-resident data and always builds it
with ``device="cpu"``. Buffers therefore arrive here already on the host.
"""
from __future__ import annotations

import asyncio
import logging
import math
import uuid
from collections.abc import Mapping
from multiprocessing import shared_memory as _shm
from typing import Callable, TypedDict

import numpy as np
import torch

from .base import Relay, RelayOperation, register_relay
from .cuda_ipc import ContiguousSlotAllocator

logger = logging.getLogger(__name__)


class ShmTransferInfo(TypedDict, total=False):
    shm_name: str
    size: int
    req_id: str
    offset: int
    pooled: bool


class ShmPutMetadata(TypedDict):
    engine_id: str
    transfer_info: ShmTransferInfo


def shm_create_from_tensor(tensor: torch.Tensor) -> _shm.SharedMemory:
    t_np = tensor.numpy().reshape(-1)
    size = t_np.nbytes

    # note (Junnan Li): SharedMemory rejects size 0, and the receiver expects a block for every tensor.
    shm = _shm.SharedMemory(create=True, size=max(size, 1))
    shm_view = np.ndarray(t_np.shape, dtype=t_np.dtype, buffer=shm.buf)
    shm_view[:] = t_np[:]

    return shm


def shm_create_from_chunks(chunks: list[torch.Tensor]) -> _shm.SharedMemory:
    """A block holding the byte chunks in order, each copied into it once."""
    size_bytes = sum(chunk.numel() for chunk in chunks)
    shm = _shm.SharedMemory(create=True, size=max(size_bytes, 1))
    if size_bytes > 0:
        # note (ratish): the block exists before the copy and no operation owns it yet, so a failed copy closes and unlinks it here.
        try:
            torch.cat(
                chunks,
                out=torch.frombuffer(shm.buf, dtype=torch.uint8, count=size_bytes),
            )
        except BaseException:
            shm.close()
            shm.unlink()
            raise
    else:
        pass
    return shm


class ShmOperation(RelayOperation):
    """Base class implementation for SHM operations."""

    def __init__(self, metadata: Mapping[str, object] | ShmPutMetadata) -> None:
        self._metadata = metadata  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.completed = False

    @property
    def metadata(self) -> Mapping[str, object] | ShmPutMetadata:
        return (
            self._metadata
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken


class ShmPutOperation(ShmOperation):
    """Sender-side handle; completion means the receiver consumed the block."""

    def __init__(
        self,
        metadata: ShmPutMetadata,
        shm_obj: _shm.SharedMemory | None,
        *,
        shm_name: str,
        release_cb: Callable[[], None],
        pooled: bool = False,
    ) -> None:
        super().__init__(metadata)
        self.shm_name = shm_name
        self.release_cb = release_cb
        self.pooled = pooled
        self.receiver_done = asyncio.get_running_loop().create_future()
        if shm_obj is not None and not pooled:
            shm_obj.close()
        else:
            pass

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass
        try:
            await asyncio.wait_for(self.receiver_done, timeout=timeout)
        except TimeoutError as exc:
            if not self.pooled:
                self.unlink_if_present()
            else:
                pass
            raise TimeoutError(
                f"SHM block {self.shm_name} was not consumed in time"
            ) from exc
        except Exception:
            if not self.pooled:
                self.unlink_if_present()
            else:
                pass
            raise
        finally:
            self.completed = True
            self.release_cb()

    def mark_receiver_done(self) -> None:
        if not self.receiver_done.done():
            self.receiver_done.set_result(None)
        else:
            pass

    def mark_receiver_failed(self, exc: BaseException) -> None:
        if not self.receiver_done.done():
            self.receiver_done.set_exception(exc)
        else:
            pass

    def unlink_if_present(self) -> None:
        if self.pooled:
            return
        else:
            pass
        try:
            shm = _shm.SharedMemory(name=self.shm_name)
        except FileNotFoundError:
            return
        try:
            shm.unlink()
        finally:
            shm.close()


class ShmGetOperation(ShmOperation):
    """Receiver-side copy from SHM to destination tensor."""

    def __init__(
        self,
        metadata: Mapping[str, object] | ShmPutMetadata,
        dest_tensor: torch.Tensor,
        *,
        pool_cache: dict[str, _shm.SharedMemory] | None = None,
    ) -> None:
        super().__init__(metadata)
        self.transfer_info = metadata["transfer_info"]
        self.dest_tensor = dest_tensor
        self.pool_cache = pool_cache

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass

        shm_name = self.transfer_info["shm_name"]
        size = int(self.transfer_info["size"])
        offset = int(self.transfer_info.get("offset", 0))
        pooled = bool(self.transfer_info.get("pooled", False))

        try:
            if pooled and self.pool_cache is not None:
                existing_shm = self.pool_cache.get(shm_name)
                if existing_shm is None:
                    try:
                        existing_shm = _shm.SharedMemory(name=shm_name)
                    except FileNotFoundError as exc:
                        raise RuntimeError(f"SHM pool {shm_name} not found.") from exc
                    self.pool_cache[shm_name] = existing_shm
                else:
                    pass
                if size > 0:
                    shm_array = np.ndarray(
                        (size,), dtype=np.uint8, buffer=existing_shm.buf, offset=offset
                    )
                    src_tensor = torch.from_numpy(shm_array)
                    dest_view = self.dest_tensor.view(torch.uint8).reshape(-1)
                    if dest_view.numel() < size:
                        raise ValueError(
                            f"SHM destination has {dest_view.numel()} bytes, "
                            f"but transfer requires {size} bytes"
                        )
                    else:
                        pass
                    dest_view[:size].copy_(src_tensor[:size])
                else:
                    pass
                return
            else:
                pass

            try:
                existing_shm = _shm.SharedMemory(name=shm_name)
            except FileNotFoundError:
                raise RuntimeError(f"SHM block {shm_name} not found.")

            try:
                shm_array = np.ndarray(
                    (size,), dtype=np.uint8, buffer=existing_shm.buf, offset=offset
                )
                src_tensor = torch.from_numpy(shm_array)

                dest_view = self.dest_tensor.view(torch.uint8).reshape(-1)
                if dest_view.numel() < size:
                    raise ValueError(
                        f"SHM destination has {dest_view.numel()} bytes, "
                        f"but transfer requires {size} bytes"
                    )
                else:
                    pass
                dest_view[:size].copy_(src_tensor[:size])

            finally:
                existing_shm.close()
                if not pooled:
                    try:
                        existing_shm.unlink()
                    except FileNotFoundError:
                        logger.debug("SHM block %s was already unlinked", shm_name)
                else:
                    pass

        finally:
            self.completed = True


@register_relay("shm")
class ShmRelay(Relay):
    def __init__(
        self,
        engine_id: str,
        slot_size_mb: int = 64,
        credits: int = 2,
        device: str = "cpu",
        *,
        use_segment_pool: bool = False,
        pool_size_mb: int | None = None,
        slot_size_kb: int = 64,
    ):
        self.engine_id = engine_id
        self.device = device
        self.sem = asyncio.Semaphore(credits)
        self.slot_size_bytes = slot_size_mb * 1024 * 1024
        self.use_segment_pool = use_segment_pool
        self.slot_unit_bytes = max(4096, slot_size_kb * 1024)
        self.pool_bytes = (
            pool_size_mb * 1024 * 1024
            if pool_size_mb is not None
            else max(self.slot_size_bytes, 16 * 1024 * 1024)
        )
        self.pool_shm: _shm.SharedMemory | None = None
        self.pool_tensor: torch.Tensor | None = None
        self.slot_allocator: ContiguousSlotAllocator | None = None
        self.remote_pool_cache: dict[str, _shm.SharedMemory] = {}
        if self.use_segment_pool:
            self.init_segment_pool()
        else:
            pass

    def init_segment_pool(self) -> None:
        slot_count = max(1, self.pool_bytes // self.slot_unit_bytes)
        self.pool_bytes = slot_count * self.slot_unit_bytes
        self.pool_shm = _shm.SharedMemory(create=True, size=self.pool_bytes)
        self.pool_tensor = torch.frombuffer(
            self.pool_shm.buf, dtype=torch.uint8, count=self.pool_bytes
        )
        self.slot_allocator = ContiguousSlotAllocator(
            slot_count=slot_count, slot_size=self.slot_unit_bytes
        )

    async def put_async(
        self,
        tensor: torch.Tensor,
        request_id: str | None = None,
        dst_rank: int | None = None,
        receiver_id: str | None = None,
    ) -> ShmPutOperation:
        if self.use_segment_pool and self.pool_shm is not None and self.slot_allocator is not None:
            flat = tensor.contiguous().view(torch.uint8).reshape(-1)
            size_bytes = int(flat.numel())
            num_slots = max(1, math.ceil(max(size_bytes, 1) / self.slot_unit_bytes))
            if num_slots <= self.slot_allocator.slot_count:
                await self.sem.acquire()
                try:
                    alloc = await self.slot_allocator.acquire_async(num_slots)
                except BaseException:
                    self.sem.release()
                    raise
                offset = alloc.offset
                try:
                    if size_bytes > 0:
                        assert self.pool_tensor is not None
                        self.pool_tensor[offset : offset + size_bytes].copy_(flat)
                    else:
                        pass
                    return self.pooled_put_operation(
                        offset=offset,
                        num_slots=num_slots,
                        size_bytes=size_bytes,
                        request_id=request_id,
                    )
                except BaseException:
                    self.slot_allocator.release(offset, num_slots)
                    self.sem.release()
                    raise
            else:
                pass
        else:
            pass

        await self.sem.acquire()

        try:
            shm = shm_create_from_tensor(tensor)
            return self.put_operation(
                shm, tensor.numel() * tensor.element_size(), request_id
            )
        except Exception:
            self.sem.release()
            raise

    async def put_chunks_async(
        self, chunks: list[torch.Tensor], request_id: str | None = None
    ) -> ShmPutOperation:
        """Sends byte chunks as one block, copying each chunk into it once."""
        if self.use_segment_pool and self.pool_shm is not None and self.slot_allocator is not None:
            size_bytes = sum(chunk.numel() for chunk in chunks)
            num_slots = max(1, math.ceil(max(size_bytes, 1) / self.slot_unit_bytes))
            if num_slots <= self.slot_allocator.slot_count:
                await self.sem.acquire()
                try:
                    alloc = await self.slot_allocator.acquire_async(num_slots)
                except BaseException:
                    self.sem.release()
                    raise
                offset = alloc.offset
                try:
                    if size_bytes > 0:
                        assert self.pool_tensor is not None
                        torch.cat(
                            chunks,
                            out=self.pool_tensor[offset : offset + size_bytes],
                        )
                    else:
                        pass
                    return self.pooled_put_operation(
                        offset=offset,
                        num_slots=num_slots,
                        size_bytes=size_bytes,
                        request_id=request_id,
                    )
                except BaseException:
                    self.slot_allocator.release(offset, num_slots)
                    self.sem.release()
                    raise
            else:
                pass
        else:
            pass

        await self.sem.acquire()

        try:
            shm = shm_create_from_chunks(chunks)
            return self.put_operation(
                shm, sum(chunk.numel() for chunk in chunks), request_id
            )
        except Exception:
            self.sem.release()
            raise

    def pooled_put_operation(
        self,
        *,
        offset: int,
        num_slots: int,
        size_bytes: int,
        request_id: str | None,
    ) -> ShmPutOperation:
        assert self.pool_shm is not None and self.slot_allocator is not None
        if request_id is None:
            request_id = str(uuid.uuid4())
        else:
            pass
        shm_name = self.pool_shm.name
        allocator = self.slot_allocator
        released = False

        def _release() -> None:
            nonlocal released
            if released:
                return
            else:
                pass
            released = True
            allocator.release(offset, num_slots)
            self.sem.release()

        metadata: ShmPutMetadata = {
            "engine_id": self.engine_id,
            "transfer_info": {
                "shm_name": shm_name,
                "size": size_bytes,
                "req_id": request_id,
                "offset": offset,
                "pooled": True,
            },
        }
        return ShmPutOperation(
            metadata,
            None,
            shm_name=shm_name,
            release_cb=_release,
            pooled=True,
        )

    def put_operation(
        self, shm: _shm.SharedMemory, size_bytes: int, request_id: str | None
    ) -> ShmPutOperation:
        if request_id is None:
            request_id = str(uuid.uuid4())
        else:
            pass
        metadata: ShmPutMetadata = {
            "engine_id": self.engine_id,
            "transfer_info": {
                "shm_name": shm.name,
                "size": size_bytes,
                "req_id": request_id,
            },
        }
        return ShmPutOperation(
            metadata,
            shm,
            shm_name=shm.name,
            release_cb=self.sem.release,
        )

    async def get_async(
        self,
        metadata: Mapping[str, object] | ShmPutMetadata,
        dest_tensor: torch.Tensor,
        request_id: str | None = None,
    ) -> ShmGetOperation:
        # Note: metadata validation is implicit here based on usage in test
        return ShmGetOperation(
            metadata=metadata,
            dest_tensor=dest_tensor,
            pool_cache=self.remote_pool_cache,
        )

    def cleanup(self, request_id: str) -> None:
        pass

    def close(self) -> None:
        for cached_shm in self.remote_pool_cache.values():
            try:
                cached_shm.close()
            except Exception:
                pass
        self.remote_pool_cache.clear()
        self.pool_tensor = None
        if self.pool_shm is not None:
            try:
                self.pool_shm.close()
            except Exception:
                pass
            try:
                self.pool_shm.unlink()
            except FileNotFoundError:
                pass
            self.pool_shm = None
        else:
            pass

    # Optional hook for tests
    def reset_pool(self):
        pass
