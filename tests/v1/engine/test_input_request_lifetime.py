# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The input thread keeps nothing of a request once it is queued."""

import gc
import weakref
from queue import Queue
from types import SimpleNamespace

import pytest

from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    # No engine is started, so there is no device state to clean up.
    return False


class _Request:
    pass


def test_a_queued_request_is_held_only_by_the_input_queue():
    # A multi-image request is as large as its images: the input thread must
    # not keep it (or the frames it was decoded from) until the next message.
    proc = object.__new__(EngineCoreProc)
    proc.input_queue = Queue()
    proc.aborts_queue = Queue()
    request = _Request()
    gone = weakref.ref(request)
    proc.preprocess_add_request = lambda req: (req, 0)
    frames = [SimpleNamespace(buffer=EngineCoreRequestType.ADD.value), object()]
    socket = SimpleNamespace(recv_multipart=lambda copy: frames)
    decoded = [request]
    decoder = SimpleNamespace(decode=lambda data_frames: decoded.pop())
    del request

    proc._read_input(socket, None, decoder, decoder)
    request_type, (queued, _) = proc.input_queue.get_nowait()
    assert request_type == EngineCoreRequestType.ADD and queued is gone()
    del queued
    gc.collect()
    assert gone() is None
