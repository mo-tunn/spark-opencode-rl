"""Small adapter for Harbor's direct Modal backend and a verified workspace image."""

import os
import time

import modal
from harbor.environments.modal import ModalEnvironment

from .harbor_tasks import WORKSPACE_SENTINEL

SANDBOX_INITIALIZATION_SECONDS: list[float] = []


class ProjectModalEnvironment(ModalEnvironment):
    @classmethod
    def preflight(cls) -> None:
        if os.environ.get("MODAL_IS_REMOTE") != "1":
            super().preflight()

    async def _create_sandbox(self, **kwargs):
        if self.task_env_config.docker_image != WORKSPACE_SENTINEL or self._uses_compose:
            raise ValueError("Project sandbox requires the prewarmed direct workspace image")
        self._image = modal.Image.from_id(os.environ["SPARK_WORKSPACE_IMAGE"])
        started = time.perf_counter()
        try:
            return await super()._create_sandbox(**kwargs)
        finally:
            SANDBOX_INITIALIZATION_SECONDS.append(time.perf_counter() - started)
