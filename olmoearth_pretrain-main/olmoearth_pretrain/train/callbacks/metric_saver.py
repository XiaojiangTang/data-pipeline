import dataclasses
import json
import logging
import os
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import Any, Dict, List, Optional

from olmo_core.aliases import PathOrStr
from olmo_core.distributed.utils import get_rank
from olmo_core.train.callbacks.callback import Callback

log = logging.getLogger(__name__)


@dataclass
class MetricSaverCallback(Callback):
    """
    Save training metrics locally in two forms:
    1. metrics.jsonl  -> append one JSON record per saved step
    2. metrics.json   -> overwrite with latest metrics snapshot

    Suitable for offline training when wandb is inconvenient.
    """

    history_metrics_fname: str = "metrics.jsonl"
    latest_metrics_fname: str = "metrics.json"

    metrics_to_capture: Optional[List[str]] = None
    save_interval: Optional[int] = None
    fixed_steps: Optional[List[int]] = None
    enabled: bool = True

    _metrics: Optional[Dict[str, Any]] = dataclasses.field(default=None, repr=False)
    _metrics_step: int = dataclasses.field(default=0, repr=False)
    _last_saved_step: int = dataclasses.field(default=-1, repr=False)

    @property
    def metrics(self) -> Optional[Dict[str, Any]]:
        return self._metrics

    def log_metrics(self, step: int, metrics: Dict[str, float]):
        if not self.enabled or get_rank() != 0:
            return

        if self._metrics is None:
            self._metrics = {}

        if step >= self._metrics_step:
            filtered_metrics: Dict[str, Any] = metrics
            if self.metrics_to_capture is not None:
                filtered_metrics = {
                    k: v
                    for k, v in metrics.items()
                    if any(fnmatch(k, pattern) for pattern in self.metrics_to_capture)
                }

            self._metrics.update(filtered_metrics)
            self._metrics_step = step

        should_save = False
        if self.save_interval is not None and self.save_interval > 0:
            if step % self.save_interval == 0:
                should_save = True
        if self.fixed_steps is not None and step in self.fixed_steps:
            should_save = True

        if not should_save:
            return

        # 避免同一个 step 被重复追加
        if step == self._last_saved_step:
            return

        if self._metrics is None:
            return

        self._append_history(self.history_metrics_fname, step, self._metrics)
        self._write_latest(self.latest_metrics_fname, step, self._metrics)
        self._last_saved_step = step

    def close(self):
        if not self.enabled or get_rank() != 0:
            return

        if self._metrics is not None:
            # 训练结束时刷新 latest
            self._write_latest(self.latest_metrics_fname, self._metrics_step, self._metrics)

            # 如果最后一个 step 还没写进 history，则补写一次
            if self._metrics_step != self._last_saved_step:
                self._append_history(self.history_metrics_fname, self._metrics_step, self._metrics)
                self._last_saved_step = self._metrics_step

            log.info(
                f"Final metrics from step {self._metrics_step} saved to "
                f"'{os.path.join(str(self.trainer.save_folder), self.latest_metrics_fname)}'"
            )

        self._metrics = None
        self._metrics_step = 0
        self._last_saved_step = -1

    def _append_history(self, fname: str, step: int, metrics: Dict[str, Any]) -> PathOrStr:
        path = self._get_local_path(fname)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        record = {"step": int(step)}
        for k, v in metrics.items():
            record[k] = self._to_jsonable(v)

        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return path

    def _write_latest(self, fname: str, step: int, metrics: Dict[str, Any]) -> PathOrStr:
        path = self._get_local_path(fname)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        payload = {"step": int(step)}
        for k, v in metrics.items():
            payload[k] = self._to_jsonable(v)

        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)

        return path

    def _get_local_path(self, fname: str) -> str:
        return os.path.join(str(self.trainer.save_folder), fname)

    def _to_jsonable(self, value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, dict):
            return {str(k): self._to_jsonable(v) for k, v in value.items()}

        if isinstance(value, (list, tuple)):
            return [self._to_jsonable(v) for v in value]

        # torch / numpy scalar 常见情况
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass

        # 兜底
        return str(value)