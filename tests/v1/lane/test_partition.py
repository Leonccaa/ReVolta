# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lane SM partitions: platform rules (CPU) and confinement (GPU, optional)."""

import pytest
import torch

from vllm.v1.lane import partition as lp


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False


@pytest.mark.parametrize(
    "major,sms,expected",
    [
        (7, 1, 2),
        (7, 55, 56),
        (7, 56, 56),
        (8, 3, 4),
        (8, 41, 42),
        (12, 20, 24),
        (9, 8, 8),
    ],
)
def test_granularity_rounds_up(major, sms, expected):
    assert lp.sm_granularity(major).round_up(sms) == expected


@pytest.mark.parametrize(
    "major,sms,expected",
    [
        (7, 78, 78),
        (7, 79, 78),
        (7, 1, 0),
        (7, -2, 0),
        (8, 3, 0),
        (8, 5, 4),
        (12, 130, 128),
    ],
)
def test_granularity_rounds_down(major, sms, expected):
    assert lp.sm_granularity(major).round_down(sms) == expected


def test_partition_status():
    assert lp.partition_status((7, 0), 13000) == (True, "ok")
    ok, reason = lp.partition_status((7, 0), 12040)
    assert not ok and "12.5" in reason
    ok, reason = lp.partition_status((8, 6), 13000)
    assert not ok and "not verified" in reason


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_partition_confines_kernels():  # pragma: no cover - GPU only
    triton = pytest.importorskip("triton")
    tl = pytest.importorskip("triton.language")

    @triton.jit
    def smid(out):
        pid = tl.program_id(0)
        sm = tl.inline_asm_elementwise(
            "mov.u32 $0, %smid;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
        acc = pid.to(tl.float32)
        for _ in range(2000):
            acc = acc * 1.0000001 + 1.0
        tl.store(out + pid, sm + (acc * 0).to(tl.int32))

    props = torch.cuda.get_device_properties(0)
    ok, reason = lp.partition_status((props.major, props.minor), lp.driver_version())
    if not ok:
        pytest.skip(reason)
    part = lp.create_partition(torch.device("cuda", 0), 24)
    out = torch.full((4000,), -1, dtype=torch.int32, device="cuda")
    torch.accelerator.synchronize()
    with torch.cuda.stream(part.stream):
        smid[(4000,)](out)
    part.stream.synchronize()
    assert len(set(out.tolist())) == part.sms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_full_tier_leaves_sms_to_the_main_path():  # pragma: no cover - GPU only
    props = torch.cuda.get_device_properties(0)
    ok, reason = lp.partition_status((props.major, props.minor), lp.driver_version())
    if not ok:
        pytest.skip(reason)
    total = props.multi_processor_count
    whole = lp.full_partition(torch.device("cuda", 0), 0)
    assert whole.sms == whole.total_sms == total
    # Its own stream: torch hands out pool streams round-robin, 32 per
    # priority, so 32 cover the default-priority pool.
    pool = {torch.cuda.Stream(0).cuda_stream for _ in range(32)}
    pool.add(torch.cuda.current_stream(0).cuda_stream)
    assert whole.stream.cuda_stream not in pool
    with torch.cuda.stream(whole.stream):
        y = torch.ones(1024, device="cuda") * 2
    whole.stream.synchronize()
    assert y.sum().item() == 2048
    part = lp.full_partition(torch.device("cuda", 0), 2)
    step = lp.sm_granularity(props.major).step
    assert total - 2 - step < part.sms <= total - 2


def test_full_partition_rounds_the_reserve(monkeypatch):
    # V100: 80 SMs, 2-SM granularity. A reserve of 3 leaves 77, rounded down to
    # 76 so at least 3 SMs stay with the main path; a reserve that leaves
    # less than the smallest partition is an error.
    props = type("Props", (), {"multi_processor_count": 80, "major": 7})()
    monkeypatch.setattr(lp.torch.cuda, "get_device_properties", lambda d: props)
    asked: list[int] = []
    monkeypatch.setattr(lp, "create_partition", lambda d, sms: asked.append(sms))
    lp.full_partition("cuda:0", 3)
    lp.full_partition("cuda:0", 2)
    assert asked == [76, 78]
    with pytest.raises(RuntimeError, match="main_reserved_sms 79"):
        lp.full_partition("cuda:0", 79)
