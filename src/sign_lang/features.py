"""Configurable one-hand and two-hand feature extraction for ISL gestures.

No alphabet letters or sign-language-specific class lists are hardcoded here.
Class labels always come from the configured ISL dataset or user config.

Feature extraction preserves:
  - Handedness (Left vs. Right slots; no forced mirroring by default)
  - Hand position in the camera frame (optional wrist coords)
  - Palm orientation (wrist->middle_mcp, index_mcp->pinky_mcp, and palm normal)
  - Intra-hand finger geometry (pairwise distances and joint curl angles)
  - Inter-hand relationships when max_hands == 2 (wrist-to-wrist vector/distance
    and fingertip-to-other-hand distances)
  - Temporal movement (multi-hand velocity and sequence windows with deltas)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .types import HandLandmarks, HandObservation

# MediaPipe 21-point hand topology indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)

# Generic intra-hand pairwise distances capturing relative finger closure/spread
DISTANCE_PAIRS = (
    (THUMB_TIP, INDEX_TIP),
    (THUMB_TIP, MIDDLE_TIP),
    (THUMB_TIP, RING_TIP),
    (THUMB_TIP, PINKY_TIP),
    (INDEX_TIP, MIDDLE_TIP),
    (MIDDLE_TIP, RING_TIP),
    (RING_TIP, PINKY_TIP),
    (INDEX_TIP, WRIST),
    (MIDDLE_TIP, WRIST),
    (RING_TIP, WRIST),
    (PINKY_TIP, WRIST),
    (THUMB_TIP, INDEX_MCP),
    (THUMB_TIP, MIDDLE_MCP),
    (THUMB_TIP, RING_MCP),
    (THUMB_TIP, PINKY_MCP),
)

# Joint triplets (a, b, c) where angle is measured at vertex b
JOINT_ANGLE_TRIPLETS = (
    (THUMB_CMC, THUMB_MCP, THUMB_IP),
    (THUMB_MCP, THUMB_IP, THUMB_TIP),
    (INDEX_MCP, INDEX_PIP, INDEX_DIP),
    (INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP),
    (MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP),
    (RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP),
    (PINKY_PIP, PINKY_DIP, PINKY_TIP),
)


@dataclass(frozen=True)
class FeatureConfig:
    """Configurable landmark feature layout for ISL datasets."""

    max_hands: int = 2  # 1 for single-hand experiments, 2 for full ISL support
    include_per_hand_coords: bool = True  # 63 dims/hand (wrist-centered, optionally scaled)
    include_geometry: bool = True  # 25 dims/hand (15 distances + 10 joint angles)
    include_position: bool = True  # 3 dims/hand (normalized image-frame wrist x, y, z)
    include_orientation: bool = True  # 9 dims/hand (up, across, and palm normal unit vectors)
    include_inter_hand: bool = True  # 15 dims when max_hands == 2 (relative two-hand cues)
    include_presence_mask: bool = True  # 1 dim/hand (0.0 absent, 1.0 present)
    scale_normalize: bool = True  # scale wrist-centered coords by palm length
    mirror_left_to_right: bool = False  # OFF by default so left/right distinction is preserved

    def validate(self) -> None:
        if self.max_hands not in (1, 2):
            raise ValueError(f"max_hands must be 1 or 2, got {self.max_hands}")

    def per_hand_dim(self) -> int:
        dim = 0
        if self.include_per_hand_coords:
            dim += 63
        if self.include_geometry:
            dim += len(DISTANCE_PAIRS) + len(JOINT_ANGLE_TRIPLETS)
        if self.include_position:
            dim += 3
        if self.include_orientation:
            dim += 9
        if self.include_presence_mask:
            dim += 1
        return dim

    def inter_hand_dim(self) -> int:
        if self.max_hands == 2 and self.include_inter_hand:
            # wrist_delta (3) + wrist_dist (1) + 5 left-tip->right-wrist dists (5)
            # + 5 right-tip->left-wrist dists (5) + min_tip_to_tip_dist (1) = 15
            return 15
        return 0

    def total_dim(self) -> int:
        self.validate()
        return self.max_hands * self.per_hand_dim() + self.inter_hand_dim()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureConfig":
        return cls(**data)


def normalize_landmarks(
    landmarks: np.ndarray,
    handedness: str = "Right",
    scale_normalize: bool = True,
    mirror_left_to_right: bool = False,
    eps: float = 1e-6,
) -> np.ndarray:
    """Return wrist-relative (and optionally palm-scaled) (21, 3) landmarks.

    Unlike single-hand mirroring shortcuts, `mirror_left_to_right` defaults to False
    so distinct left/right hand roles and orientations are preserved.
    """
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    if pts.shape != (21, 3):
        raise ValueError(f"Expected landmarks with shape (21, 3), got {pts.shape}")

    pts -= pts[WRIST]

    if scale_normalize:
        palm_size = float(np.linalg.norm(pts[MIDDLE_MCP]))
        if palm_size < eps:
            palm_size = float(np.max(np.linalg.norm(pts, axis=1)))
        if palm_size < eps:
            return np.zeros((21, 3), dtype=np.float32)
        pts /= palm_size

    if mirror_left_to_right and handedness.lower().startswith("l"):
        pts[:, 0] = -pts[:, 0]

    return pts


def _unit_vec(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return np.zeros(3, dtype=np.float32)
    return (v / norm).astype(np.float32)


def compute_palm_orientation(landmarks: np.ndarray) -> np.ndarray:
    """Return 9-dim palm orientation basis: [up_axis, across_axis, palm_normal]."""
    pts = np.asarray(landmarks, dtype=np.float32)
    up_axis = _unit_vec(pts[MIDDLE_MCP] - pts[WRIST])
    across_axis = _unit_vec(pts[PINKY_MCP] - pts[INDEX_MCP])
    palm_normal = _unit_vec(np.cross(up_axis, across_axis))
    return np.concatenate([up_axis, across_axis, palm_normal]).astype(np.float32)


def _joint_angles(pts: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    angles = np.empty(len(JOINT_ANGLE_TRIPLETS), dtype=np.float32)
    for idx, (a, b, c) in enumerate(JOINT_ANGLE_TRIPLETS):
        v1 = pts[a] - pts[b]
        v2 = pts[c] - pts[b]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < eps:
            angles[idx] = 0.0
        else:
            cos_val = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
            angles[idx] = float(np.arccos(cos_val)) / np.pi
    return angles


def _assign_hand_slots(
    hands: Sequence[HandLandmarks], max_hands: int
) -> list[Optional[HandLandmarks]]:
    """Assign hands deterministically to fixed slots.

    - max_hands == 1: single slot with the highest-scoring detected hand.
    - max_hands == 2: [Left slot, Right slot]. If both detections share the same
      label (rare detector swap), fill the empty slot ordered by wrist x coord.
    """
    if max_hands == 1:
        if not hands:
            return [None]
        best = max(hands, key=lambda h: h.detection_score)
        return [best]

    left: Optional[HandLandmarks] = None
    right: Optional[HandLandmarks] = None
    overflow: list[HandLandmarks] = []

    for h in sorted(hands, key=lambda item: item.detection_score, reverse=True):
        is_left = h.handedness.lower().startswith("l")
        if is_left and left is None:
            left = h
        elif (not is_left) and right is None:
            right = h
        else:
            overflow.append(h)

    for extra in overflow:
        if left is None:
            left = extra
        elif right is None:
            right = extra

    return [left, right]


def _extract_single_hand_features(
    hand: Optional[HandLandmarks], cfg: FeatureConfig
) -> np.ndarray:
    if hand is None:
        return np.zeros(cfg.per_hand_dim(), dtype=np.float32)

    parts: list[np.ndarray] = []
    norm_pts = normalize_landmarks(
        hand.landmarks,
        handedness=hand.handedness,
        scale_normalize=cfg.scale_normalize,
        mirror_left_to_right=cfg.mirror_left_to_right,
    )

    if cfg.include_per_hand_coords:
        parts.append(norm_pts.reshape(-1))

    if cfg.include_geometry:
        distances = np.array(
            [np.linalg.norm(norm_pts[i] - norm_pts[j]) for i, j in DISTANCE_PAIRS],
            dtype=np.float32,
        )
        angles = _joint_angles(norm_pts)
        parts.append(distances)
        parts.append(angles)

    if cfg.include_position:
        parts.append(np.asarray(hand.landmarks[WRIST], dtype=np.float32))

    if cfg.include_orientation:
        parts.append(compute_palm_orientation(hand.landmarks))

    if cfg.include_presence_mask:
        parts.append(np.array([1.0], dtype=np.float32))

    return np.concatenate(parts).astype(np.float32)


def _extract_inter_hand_features(
    left: Optional[HandLandmarks], right: Optional[HandLandmarks]
) -> np.ndarray:
    if left is None or right is None:
        return np.zeros(15, dtype=np.float32)

    l_pts = np.asarray(left.landmarks, dtype=np.float32)
    r_pts = np.asarray(right.landmarks, dtype=np.float32)

    wrist_delta = r_pts[WRIST] - l_pts[WRIST]
    wrist_dist = np.array([float(np.linalg.norm(wrist_delta))], dtype=np.float32)

    l_tips_to_r_wrist = np.array(
        [np.linalg.norm(l_pts[t] - r_pts[WRIST]) for t in FINGERTIPS],
        dtype=np.float32,
    )
    r_tips_to_l_wrist = np.array(
        [np.linalg.norm(r_pts[t] - l_pts[WRIST]) for t in FINGERTIPS],
        dtype=np.float32,
    )

    min_tip_dist = float(
        min(
            np.linalg.norm(l_pts[lt] - r_pts[rt])
            for lt in FINGERTIPS
            for rt in FINGERTIPS
        )
    )
    return np.concatenate(
        [
            wrist_delta,
            wrist_dist,
            l_tips_to_r_wrist,
            r_tips_to_l_wrist,
            np.array([min_tip_dist], dtype=np.float32),
        ]
    ).astype(np.float32)


def extract_observation_features(
    observation: HandObservation,
    config: Optional[FeatureConfig] = None,
) -> np.ndarray:
    """Convert a 0-, 1-, or 2-hand observation into a fixed-length feature vector."""
    cfg = config or FeatureConfig()
    cfg.validate()

    slots = _assign_hand_slots(observation.hands, max_hands=cfg.max_hands)
    parts = [_extract_single_hand_features(slot, cfg) for slot in slots]
    if cfg.max_hands == 2 and cfg.include_inter_hand:
        parts.append(_extract_inter_hand_features(slots[0], slots[1]))

    vec = np.concatenate(parts).astype(np.float32)
    assert vec.shape == (cfg.total_dim(),), f"Unexpected feature dim {vec.shape}"
    return vec


def observation_to_slot_landmarks(
    observation: HandObservation,
    max_hands: int = 2,
    scale_normalize: bool = True,
) -> list[Optional[np.ndarray]]:
    """Return normalized (21, 3) landmarks per hand slot for velocity tracking."""
    slots = _assign_hand_slots(observation.hands, max_hands=max_hands)
    out: list[Optional[np.ndarray]] = []
    for hand in slots:
        if hand is None:
            out.append(None)
        else:
            # Keep raw image-frame wrist coordinates combined with shape so
            # both finger articulation and gross hand translation register as motion.
            shape_pts = normalize_landmarks(
                hand.landmarks,
                handedness=hand.handedness,
                scale_normalize=scale_normalize,
                mirror_left_to_right=False,
            )
            wrist_pos = np.asarray(hand.landmarks[WRIST], dtype=np.float32)
            out.append(shape_pts + wrist_pos)
    return out


def build_sequence_tensor(
    frame_features: Sequence[np.ndarray],
    target_length: int,
    append_deltas: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack variable-length frame feature vectors into a padded (T, D) tensor.

    Prepares temporal landmark sequences for future dynamic alphabet and word
    sequence classifiers (e.g., 1D-CNN, GRU, BiLSTM, Transformer).
    Returns (tensor, valid_mask).
    """
    if target_length <= 0:
        raise ValueError("target_length must be positive")
    if not frame_features:
        raise ValueError("frame_features cannot be empty")

    arr = np.stack([np.asarray(f, dtype=np.float32) for f in frame_features], axis=0)
    if append_deltas:
        deltas = np.zeros_like(arr)
        if arr.shape[0] > 1:
            deltas[1:] = arr[1:] - arr[:-1]
        arr = np.concatenate([arr, deltas], axis=1)

    feat_dim = arr.shape[1]
    out = np.zeros((target_length, feat_dim), dtype=np.float32)
    mask = np.zeros((target_length,), dtype=bool)

    if arr.shape[0] >= target_length:
        # Keep the most recent target_length frames
        out[:] = arr[-target_length:]
        mask[:] = True
    else:
        n = arr.shape[0]
        out[:n] = arr
        mask[:n] = True

    return out, mask


def augment_landmarks(
    landmarks: np.ndarray,
    rng: np.random.Generator,
    max_rotation_deg: float = 10.0,
    scale_jitter: float = 0.06,
    noise_std: float = 0.008,
) -> np.ndarray:
    """Apply conservative label-preserving geometric jitter to landmarks.

    Keep rotation small because hand orientation can distinguish signs across
    sign languages (verify per-class label invariance on your ISL dataset).
    """
    pts = np.asarray(landmarks, dtype=np.float32).copy()

    theta = np.deg2rad(rng.uniform(-max_rotation_deg, max_rotation_deg))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    pts = pts @ rot_z.T

    scale = rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter, size=(1, 3)).astype(
        np.float32
    )
    pts *= scale
    pts += rng.normal(0.0, noise_std, size=pts.shape).astype(np.float32)
    return pts
