# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from torch.distributed import ProcessGroup


class FakeProcessGroup(ProcessGroup):
    """A process group without a backend, labeled for teardown assertions."""

    def __init__(self, label: str) -> None:
        super().__init__(0, 1)
        self.label = label
