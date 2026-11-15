"""Notification-drain resilience for PriorityAudioArbiter."""

import asyncio

from src.arbiter.arbiter import PriorityAudioArbiter, SystemState


class _BoomTTS:
    """Every spoken delivery fails, as a dead TTS provider or missing notify-send would."""

    def __init__(self):
        self.calls = 0

    async def speak_async(self, text):
        self.calls += 1
        raise RuntimeError("TTS provider unavailable")


def test_failed_notification_delivery_does_not_lose_message_or_wedge_state():
    arbiter = PriorityAudioArbiter(tts_engine=_BoomTTS(), earcon_engine=None)

    async def _drive():
        # enqueue_notification spawns a background drain; give it a moment to run.
        await arbiter.enqueue_notification(priority=1, message="backup finished")
        await asyncio.sleep(0.2)

    asyncio.run(_drive())

    # The message must not be silently dropped by a failed speak.
    assert any(msg == "backup finished" for _prio, msg in arbiter.notification_queue), (
        f"notification lost after a failed speak: {arbiter.notification_queue!r}"
    )
    # The arbiter must not stay stuck in ASSISTANT_SPEAKING, which would block
    # every later notification until an unrelated IDLE transition.
    assert arbiter.current_state != SystemState.ASSISTANT_SPEAKING, (
        f"arbiter wedged in {arbiter.current_state} after a failed speak"
    )
