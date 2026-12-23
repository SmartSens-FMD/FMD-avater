"""Per-block motion prompts."""

CAMERA_GAZE_PROMPT = "The person keeps their eyes directed at the camera, with natural blinks."
CAMERA_PROMPT = "Static camera, locked-down shot."


NO_ACTION_SPEAKING_PROMPT = (
    "The person speaks naturally to the camera while facing forward, with subtle head "
    "movements and facial expressions accompanying the speech. " + CAMERA_GAZE_PROMPT + " " + CAMERA_PROMPT
)
DEFAULT_SPEAKING_PROMPT = (
    "The person speaks naturally to the camera while facing forward, "
    "with subtle head movements and facial expressions. "
    "Occasionally, one hand makes a small, gentle explanatory gesture near waist level, "
    "then returns to rest. Both hands stay relaxed and apart, without raising them high, "
    "clasping, or crossing them. " + CAMERA_GAZE_PROMPT + " " + CAMERA_PROMPT
)
RANDOM_SPEAKING_PROMPTS = (
    ("no_action", NO_ACTION_SPEAKING_PROMPT),
    ("presenter", DEFAULT_SPEAKING_PROMPT),
)
LISTENING_SPEAKING_PROMPT = (
    "The person speaks naturally to the camera while facing forward, showing clear active listening "
    "reactions as they converse. Noticeable affirming nods, distinct attentive head tilts, and "
    "expressive eyebrow movements accompany the speech. The person keeps their eyes directed at "
    "the camera, with natural blinks. Static camera, locked-down shot."
)
NODDING_SPEAKING_PROMPT = (
    "The person speaks naturally to the camera while facing forward, nodding their head clearly in "
    "acknowledgement a few times as they talk, lowering their chin deeply then bringing their head "
    "upright, with natural pauses between nods. Relaxed, focused expression, looking directly into "
    "the camera, natural blinks. Same person, clothing and background. Static "
    "camera, fixed framing and steady lighting."
)
THINKING_SPEAKING_PROMPT = (
    "The person speaks naturally to the camera while facing forward, visibly thinking and "
    "organizing their thoughts while talking. They make distinct thoughtful expressions, clearly "
    "furrowing their brow, tilting their head, and briefly glancing upward before nodding as they "
    "continue speaking. The person keeps their eyes mostly directed at the camera, with natural "
    "blinks. Static camera, locked-down shot."
)


def random_speaking_prompt(rng, *, final_audio_chunk: bool = False, policy: str = "binary"):
    if policy == "presenter_weighted":
        if final_audio_chunk:
            return "listening", LISTENING_SPEAKING_PROMPT
        draw = rng.random()
        if draw < 0.5:
            return "presenter", DEFAULT_SPEAKING_PROMPT
        if draw < 0.7:
            return "listening", LISTENING_SPEAKING_PROMPT
        if draw < 0.9:
            return "nodding", NODDING_SPEAKING_PROMPT
        return "thinking", THINKING_SPEAKING_PROMPT
    if policy != "binary":
        raise ValueError("Unknown chunk prompt policy")
    if final_audio_chunk:
        return "no_action", NO_ACTION_SPEAKING_PROMPT
    return rng.choice(RANDOM_SPEAKING_PROMPTS)
