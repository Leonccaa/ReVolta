# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import mock

import pytest
import zmq

from vllm.distributed.device_communicators.shm_broadcast import MessageQueue


def test_wait_until_ready_can_abort():
    with zmq.Context() as context, context.socket(zmq.SUB) as socket:
        socket.connect("inproc://ready")
        socket.setsockopt(zmq.RCVTIMEO, 1000)
        reader = MessageQueue.__new__(MessageQueue)
        reader._is_writer = False
        reader._is_local_reader = True
        reader.local_socket = socket

        should_abort = mock.Mock(side_effect=[False, True])
        with pytest.raises(RuntimeError, match="MQ readiness wait cancelled"):
            reader.wait_until_ready(should_abort=should_abort)


def test_wait_until_ready_default():
    with (
        zmq.Context() as context,
        context.socket(zmq.XPUB) as pub,
        context.socket(zmq.SUB) as sub,
    ):
        pub.bind("inproc://ready")
        pub.setsockopt(zmq.RCVTIMEO, 1000)
        sub.setsockopt(zmq.RCVTIMEO, 1000)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect("inproc://ready")

        writer = MessageQueue.__new__(MessageQueue)
        writer._is_writer = True
        writer.local_socket = pub
        writer.n_local_reader = 1
        writer.n_remote_reader = 0
        reader = MessageQueue.__new__(MessageQueue)
        reader._is_writer = False
        reader._is_local_reader = True
        reader.local_socket = sub

        writer.wait_until_ready()
        reader.wait_until_ready()
