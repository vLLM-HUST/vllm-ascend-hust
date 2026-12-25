# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in RFork standby example. Put examples/rfork on the worker's PYTHONPATH."""

import json
import os
import time

from rfork_activation import submission_id, wait_for_activation
from vllm.logger import logger

from vllm_ascend.worker.worker import NPUWorker


class RForkStandbyWorker(NPUWorker):
    """Delay the first model load on a dedicated single-rank replica."""

    def load_model(self) -> None:
        config = self.vllm_config
        parallel = config.parallel_config
        if (
            config.load_config.load_format != "rfork"
            or parallel.world_size != 1
            or parallel.data_parallel_size != 1
            or not config.model_config.enforce_eager
            or config.speculative_config is not None
        ):
            raise ValueError("RFork standby requires single-rank eager RFork without speculative decoding")
        options = config.load_config.model_loader_extra_config["rfork_standby"]
        job_id = submission_id()

        def record(event: str) -> None:
            data = dict(event=event, job_id=job_id, pid=os.getpid(), mono=time.monotonic(), wall=time.time())
            logger.info("RFork standby %s", json.dumps(data))

        record("enter")
        wait_for_activation(job_id, **options)
        record("resume")
        super().load_model()
        record("loaded")
