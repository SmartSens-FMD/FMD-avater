"""Temporal layout shared by the V17 sampler, reference encoder and streamer."""

FPS = 24
BLOCK_LATENTS = 6
BLOCK_FRAMES = BLOCK_LATENTS * 4
HISTORY = (BLOCK_LATENTS,) * 3  # One fixed block and two rolling blocks.
PREFIX_LATENTS = 1 + sum(HISTORY)
PREFIX_FRAMES = 1 + len(HISTORY) * BLOCK_FRAMES
