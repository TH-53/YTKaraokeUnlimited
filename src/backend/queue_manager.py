# src/backend/queue_manager.py
import threading
import queue
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class PlaybackQueueManager:
    def __init__(self, processing_pipeline_fn, window_provider=None):
        self.processing_fn = processing_pipeline_fn
        self.window_provider = window_provider
        self.queue = []
        self.current_track: Optional[Dict[str, Any]] = None
        self.lock = threading.Lock()

        # Background Prefetch Worker
        self.work_queue = queue.Queue()
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def add_to_queue(self, url: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        item = {
            "id": f"track_{int(time.time() * 1000)}",
            "url": url,
            "metadata": metadata or {},
            "status": "queued",  # queued -> processing -> ready -> error
            "audio_path": None,
            "lyrics": None,
            "error": None
        }
        with self.lock:
            self.queue.append(item)

        self.work_queue.put(item)
        self.notify_frontend("queue_updated", self.get_queue_state())
        return item

    def _worker_loop(self):
        while True:
            item = self.work_queue.get()
            if item is None:
                break

            with self.lock:
                item["status"] = "processing"
            self.notify_frontend("queue_updated", self.get_queue_state())

            try:
                # Universal Ingestion: Download, stem extraction, lyric timestamp alignment
                result = self.processing_fn(item["url"], item["metadata"])

                with self.lock:
                    item["status"] = "ready"
                    item["audio_path"] = result["audio_path"]
                    item["lyrics"] = result["lyrics"]  # JSON structured word timestamps

                logger.info(f"Track processed successfully: {item['id']}")
            except Exception as e:
                logger.error(f"Failed to process track {item['id']}: {e}")
                with self.lock:
                    item["status"] = "error"
                    item["error"] = str(e)

            self.notify_frontend("queue_updated", self.get_queue_state())
            self.work_queue.task_done()

    def play_next(self) -> Optional[Dict[str, Any]]:
        with self.lock:
            # Find first ready item
            ready_index = next((i for i, item in enumerate(self.queue) if item["status"] == "ready"), None)
            if ready_index is not None:
                self.current_track = self.queue.pop(ready_index)
                self.notify_frontend("track_started", self.current_track)
                self.notify_frontend("queue_updated", self.get_queue_state())
                return self.current_track
        return None

    def skip(self) -> Optional[Dict[str, Any]]:
        return self.play_next()

    def get_queue_state(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "current": self.current_track,
                "queue": list(self.queue)
            }

    def notify_frontend(self, event_name: str, payload: Any):
        if self.window_provider and self.window_provider():
            window = self.window_provider()
            js_code = f"window.dispatchEvent(new CustomEvent('{event_name}', {{ detail: {json.dumps(payload)} }}));"
            window.evaluate_js(js_code)
