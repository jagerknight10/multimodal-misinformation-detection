"""Rate limits shared by routing, text reading, and transcription calls."""

from ..benchmark.runner import RateLimiter


class PacedClient:
    def __init__(self, target, limiter):
        self.target, self.model, self.limiter = target, target.model, limiter

    def __getattr__(self, name):
        return getattr(self.target, name)

    def chat_media(self, *args, **kwargs):
        self.limiter.acquire()
        return self.target.chat_media(*args, **kwargs)

    def transcribe(self, *args, **kwargs):
        self.limiter.acquire()
        return self.target.transcribe(*args, **kwargs)
