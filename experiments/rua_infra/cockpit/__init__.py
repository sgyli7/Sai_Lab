"""Local Strix Halo Tactical Cockpit & Multi-View Comparison Video Tools."""

from .glfw_cockpit import run_tactical_cockpit
from .video_comparison import render_comparison_video

__all__ = [
    "render_comparison_video",
    "run_tactical_cockpit",
]
