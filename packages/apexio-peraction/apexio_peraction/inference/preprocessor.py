"""What the policy server checks and decodes in an ``obs`` before the engine sees it.

Cameras arrive as raw RGB arrays or JPEG / PNG bytes, with the instruction and the robot state; they leave as one frame
per checkpoint camera at the model's image size. Nothing here needs the engine or a GPU.
"""

import io
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from apexio_peraction.errors import PerActionError

logger = logging.getLogger(__name__)


def _opencv_decodable(raw: bytes) -> bool:
    """JPEG, or 8-bit PNG (IHDR bit depth at byte 24): formats where OpenCV's decode equals PIL's ``convert("RGB")``."""
    return raw[:2] == b"\xff\xd8" or (raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 24 and raw[24] == 8)


def decode_rgb(x, *, ctx: str) -> np.ndarray:
    """HxWx3 uint8 array (raw RGB) / encoded image bytes -> HxWx3 uint8 RGB, bytes pixel-identical to PIL
    ``Image.open(..).convert("RGB")``.

    JPEG and 8-bit PNG go through OpenCV (libjpeg-turbo / libpng straight into one RGB buffer, and the GIL is released,
    so cameras decode in parallel threads); EXIF orientation is ignored as PIL does. Other formats go through PIL.
    """
    import cv2
    from PIL import Image

    if isinstance(x, np.ndarray):
        if x.dtype != np.uint8 or x.ndim != 3 or x.shape[2] != 3:
            raise ObservationValidationError(f"{ctx}: raw image must be HxWx3 uint8, got {x.dtype} {x.shape}")
        return x
    if not isinstance(x, (bytes, bytearray)):
        raise ObservationValidationError(
            f"{ctx}: expected an HxWx3 uint8 array or encoded image bytes, got {type(x).__name__}"
        )
    raw = bytes(x)
    if _opencv_decodable(raw):
        rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION)
        if rgb is not None:
            return rgb
    try:
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    except Exception as e:
        raise ObservationValidationError(f"{ctx}: failed to decode image bytes ({e})") from e


def camera_key(camera: str) -> str:
    """The ``images`` key a client sends a checkpoint camera under (policy protocol)."""
    return f"{camera}_camera"


class ObservationValidationError(PerActionError, ValueError):
    """An ``obs`` the checkpoint cannot take: a camera or the state missing, an image that does not decode, a state of
    another size. The server answers it with a ``{"type": "error", ...}`` message instead of closing the connection."""


class ObservationPreprocessor:
    """Checks an ``obs`` and turns its images into model frames: each camera decoded, center-cropped to the model's
    aspect and resized on its own, as the training reader (``data.lerobot``) does.

    ``obs["images"]`` holds one ``<camera>_camera`` entry per checkpoint camera (``vision.cameras``); none may be
    missing.
    """

    def __init__(self, *, cameras, img_height: int, img_width: int, state_dim: int):
        self.camera_keys = tuple((camera_key(name), name) for name in cameras)
        self.img_height, self.img_width = int(img_height), int(img_width)
        self.state_dim = int(state_dim)
        self._pool: ThreadPoolExecutor | None = None  # one thread per camera: decode + resize

    @classmethod
    def from_model(cls, core) -> "ObservationPreprocessor":
        """Per-camera frames at the size the model (``PerActionConfig``) was built for; training checked the reader's
        size against it."""
        return cls(
            cameras=core.vision.cameras,
            img_height=int(core.vision.image_height),
            img_width=int(core.vision.image_width),
            state_dim=core.layout.state_dim,
        )

    def _per_camera_images(self, imgs: dict) -> dict[str, np.ndarray]:
        """Decode + resize every camera, cameras in parallel threads (OpenCV releases the GIL); ``decode`` /
        ``resize`` timings are each camera's own, summed (their total exceeds the wall time)."""
        import time

        from apexio.wire.policy import fit_image
        from apexio_peraction.inference import timing

        for client_key, _ in self.camera_keys:
            if imgs.get(client_key) is None:
                raise ObservationValidationError(f"images['{client_key}'] is required")

        def one(client_key: str):
            t0 = time.perf_counter()
            rgb = decode_rgb(imgs[client_key], ctx=f"images['{client_key}']")
            t1 = time.perf_counter()
            out = fit_image(rgb, self.img_height, self.img_width)
            return out, (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3

        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=len(self.camera_keys), thread_name_prefix="obs-decode")
        results = list(self._pool.map(one, [client_key for client_key, _ in self.camera_keys]))
        cams = {}
        for (_, name), (img, decode_ms, resize_ms) in zip(self.camera_keys, results):
            cams[name] = img
            timing.add("decode", decode_ms)
            timing.add("resize", resize_ms)
        return cams

    def preprocess(self, obs: dict) -> dict:
        """Check ``obs`` and complete it in place, returning it with ``camera_images`` (``{camera: uint8 HxWx3}`` at
        the model's size), ``instruction`` (the client's text as sent; none is ``""``) and ``state`` (float32, the
        checkpoint's ``state_dim`` values). An ``obs`` that does not fit raises :class:`ObservationValidationError`."""
        images = obs.get("images")
        if not isinstance(images, dict):
            expected = [client_key for client_key, _ in self.camera_keys]
            raise ObservationValidationError(f"client must send an 'images' dict with {expected}")
        obs["camera_images"] = self._per_camera_images(images)
        obs["instruction"] = obs.get("instruction") or ""
        raw_state = obs.get("state")
        if raw_state is None:
            raise ObservationValidationError("obs['state'] (the raw robot state) is required")
        try:
            flat = np.asarray(raw_state, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ObservationValidationError(f"state must be a flat list / array of numbers ({exc})") from exc
        if flat.size != self.state_dim:
            raise ObservationValidationError(
                f"state has {flat.size} values, the checkpoint's state_dim is {self.state_dim}"
            )
        obs["state"] = flat
        return obs
