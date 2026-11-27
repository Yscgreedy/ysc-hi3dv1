"""Progress ticks for one Hi3D refine call."""
from __future__ import annotations

# Denoise passes per output resolution: 512 -> 1, 1024 -> 2, 1536 -> 3.
PASS_COUNT = {512: 1, 1024: 2, 1536: 3}


def pass_total(steps, resolution, start_resolution):
    """Progress ticks for a run, after the optional skip that start_resolution=128 buys."""
    passes = PASS_COUNT[int(resolution)] - (1 if start_resolution == 128 else 0)
    return int(steps) * passes


class RunProgress:
    """ComfyUI's bar plus the interrupt check, over one refine call.

    Callable so it can be handed to the pipeline as its progress_callback; the
    interrupt check travels with it because every tick is a chance to cancel.
    """

    def __init__(self, steps, resolution, start_resolution):
        import comfy.model_management as mm
        from comfy.utils import ProgressBar

        self.steps = int(steps)
        self.total = pass_total(steps, resolution, start_resolution)
        self.interrupt = mm.throw_exception_if_processing_interrupted
        self._bar = ProgressBar(self.total)
        self._bar.update_absolute(0, self.total)

    def __call__(self, event):
        self.interrupt()
        self._bar.update_absolute(event.pass_index * self.steps + event.step, self.total)
