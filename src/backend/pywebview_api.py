# src/backend/pywebview_api.py
from src.backend.queue_manager import PlaybackQueueManager


class KaraokeBridgeAPI:
    def __init__(self, queue_mgr: PlaybackQueueManager):
        self.queue_mgr = queue_mgr

    def add_track(self, url: str, metadata: dict = None):
        return self.queue_mgr.add_to_queue(url, metadata)

    def play_next(self):
        return self.queue_mgr.play_next()

    def skip_track(self):
        return self.queue_mgr.skip()

    def get_queue(self):
        return self.queue_mgr.get_queue_state()
