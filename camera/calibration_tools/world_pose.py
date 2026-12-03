"""Fit ChArUco board poses and pack the tank alignment snapshot."""

import cv2
import numpy as np

#: Fewest board corners a single camera needs for a usable planar pose.  IPPE
#: needs four; six gives the solve room to breathe on the thin 4-wide strip.
MIN_WORLD_CORNERS = 6


# ============================================================
# FRAME MATH
# ============================================================

def parse_triplet(text, name):
    """Parse ``"a,b,c"`` / ``"a b c"`` into a length-3 float64 array."""
    parts = [p for p in str(text).replace(",", " ").split() if p]
    if len(parts) != 3:
        raise ValueError(f"{name} needs three numbers, got {text!r}")
    return np.array([float(p) for p in parts], dtype=np.float64)


def board_to_world(translation="0,0,0", rpy_deg="0,0,0"):
    """Return the 4x4 board->tank transform from ``--tank-t`` / ``--tank-rpy``.

    ``rpy_deg`` is fixed-axis XYZ (extrinsic roll,pitch,yaw) in degrees:
    ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
    """
    r, p, y = np.radians(parse_triplet(rpy_deg, "--tank-rpy"))
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(r), -np.sin(r)],
                   [0, np.sin(r), np.cos(r)]], dtype=np.float64)
    Ry = np.array([[np.cos(p), 0, np.sin(p)],
                   [0, 1, 0],
                   [-np.sin(p), 0, np.cos(p)]], dtype=np.float64)
    Rz = np.array([[np.cos(y), -np.sin(y), 0],
                   [np.sin(y), np.cos(y), 0],
                   [0, 0, 1]], dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = parse_triplet(translation, "--tank-t")
    return T


def _solve_board_points(obj, img, K, D, T_world_board, max_rms_px=3.0):
    """Solve a planar pose, rejecting degenerate/nonfinite/behind-camera fits.

    ``max_rms_px`` is a configurable pixel-quality gate, not a metric accuracy
    guarantee. Repeated observations are allowed, but unique object points must
    contain a two-dimensional board patch.
    """
    obj = np.asarray(obj, np.float64).reshape(-1, 3)
    img = np.asarray(img, np.float64).reshape(-1, 2)
    K = np.asarray(K, np.float64)
    D = np.asarray(D, np.float64)
    T_world_board = np.asarray(T_world_board, np.float64)
    if (len(obj) != len(img) or len(obj) < MIN_WORLD_CORNERS
            or K.shape != (3, 3) or T_world_board.shape != (4, 4)
            or any(not np.all(np.isfinite(a)) for a in (obj, img, K, D, T_world_board))
            or not np.isfinite(max_rms_px) or max_rms_px <= 0):
        return None
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        return None
    unique = np.unique(obj, axis=0)
    if (len(unique) < MIN_WORLD_CORNERS or np.linalg.matrix_rank(unique[:, :2] - unique[:, :2].mean(0)) < 2
            or not np.allclose(obj[:, 2], 0)
            or not np.allclose(T_world_board[3], [0, 0, 0, 1])
            or not np.allclose(T_world_board[:3, :3].T @ T_world_board[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(T_world_board[:3, :3]), 1., atol=1e-6)):
        return None
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    if not ok or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
        return None

    R_cb = cv2.Rodrigues(rvec)[0]              # board -> camera
    t_cb = tvec.reshape(3)
    if (not np.all(np.isfinite(R_cb))
            or np.any((obj @ R_cb.T + t_cb)[:, 2] <= 1e-6)):
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    if not np.isfinite(rms) or rms > max_rms_px:
        return None

    R_wb = T_world_board[:3, :3]               # board -> world
    t_wb = T_world_board[:3, 3]
    R_cw = R_cb @ R_wb.T                       # world -> camera
    t_cw = t_cb - R_cw @ t_wb
    center_world = -R_cw.T @ t_cw              # camera centre in world
    return {"ok": True, "rms": rms, "max_world_rms_px": float(max_rms_px), "n": len(obj),
            "R_board_cam": R_cb, "t_board_cam": t_cb,
            "R_cam_world": R_cw, "t_cam_world": t_cw,
            "center_world": center_world,
            "obj": obj, "img": img}


def solve_camera_world(corners, ids, K, D, board, board_3d, T_world_board, max_rms_px=3.0):
    """Pose of one camera in the world frame from a single board view.

    Returns a dict with ``ok`` plus, on success, ``rms`` (px), the raw
    board->camera pose (``R_board_cam``, ``t_board_cam``), ``R_cam_world``,
    ``t_cam_world`` (``X_cam = R @ X_world + t``), ``center_world`` (camera
    centre, mm), ``n`` (corners used) and the matched ``obj``/``img`` points.
    """
    if ids is None or corners is None:
        return {"ok": False, "reason": "no board"}
    idx = np.asarray(ids).flatten().astype(int)
    if (len(idx) != len(np.asarray(corners).reshape(-1, 2))
            or np.any(idx < 0) or np.any(idx >= len(board_3d))
            or len(np.unique(idx)) != len(idx)):
        return {"ok": False, "reason": "invalid or ambiguous corner IDs"}
    obj = np.asarray(board_3d, np.float64)[idx].reshape(-1, 3)
    img = np.asarray(corners, np.float64).reshape(-1, 2)
    if len(obj) < MIN_WORLD_CORNERS:
        return {"ok": False, "reason": f"only {len(obj)} corners"}

    res = _solve_board_points(obj, img, K, D, T_world_board, max_rms_px)
    if res is None:
        return {"ok": False, "reason": "pose rejected: check 2D coverage, finite values, positive depth and RMS limit"}
    return res


def combine_camera_world(results, K, D, T_world_board, max_rms_px=3.0):
    """Combine every accepted capture for one camera into a single pose.

    Captures are deliberately *not* checked for uniqueness: each picture's
    corner observations are pooled into one least-squares solve, so repeated or
    very similar views are all kept and their jitter averages out.
    """
    frames = [r for r in results if r is not None and r.get("ok")]
    if not frames:
        return {"ok": False, "reason": "no board"}
    obj = np.concatenate([r["obj"] for r in frames], axis=0)
    img = np.concatenate([r["img"] for r in frames], axis=0)
    res = _solve_board_points(obj, img, K, D, T_world_board, max_rms_px)
    if res is None:
        return {"ok": False, "reason": "solvePnP failed"}
    res["frames"] = len(frames)
    return res


def pack_world_params(best, T_world_board, spec, image_size,
                      stereo_scale="provisional"):
    """Build the ``tank_alignment.npz`` payload from per-camera solve results."""
    out = {
        # Board -> tank placement supplied by the user (measured, not solved).
        "R_board_to_tank": T_world_board[:3, :3].copy(),
        "t_board_to_tank": T_world_board[:3, 3].reshape(3, 1).copy(),
        "T_world_board": T_world_board,
        "square_length_mm": np.array(spec.square_mm, dtype=np.float64),
        "marker_length_mm": np.array(spec.marker_mm, dtype=np.float64),
        "board_size": np.array(spec.grid, dtype=int),
        "board": spec.name,
        "image_size": np.array(image_size, dtype=int),
        "stereo_scale": np.array(stereo_scale),
        "stereo_scale_provisional": np.array(stereo_scale == "provisional"),
    }
    for key in ("cam0", "cam1"):
        res = best[key]
        if res is None:
            continue
        if not res.get("ok") or not np.isfinite(res.get("rms", np.nan)):
            raise ValueError(f"cannot pack invalid {key} world pose")
        for field in ("R_board_cam", "t_board_cam", "R_cam_world", "t_cam_world", "center_world"):
            if not np.all(np.isfinite(res[field])):
                raise ValueError(f"cannot pack nonfinite {key} {field}")
        out[f"R_board_to_{key}"] = res["R_board_cam"]
        out[f"t_board_to_{key}"] = res["t_board_cam"].reshape(3, 1)
        out[f"R_{key}_world"] = res["R_cam_world"]
        out[f"t_{key}_world"] = res["t_cam_world"].reshape(3, 1)
        out[f"{key}_center_world"] = res["center_world"]
        out[f"{key}_frames"] = np.array(res.get("frames", 1), dtype=int)
        out[f"{key}_rms_px"] = np.array(res["rms"], dtype=np.float64)
        out[f"{key}_max_rms_px"] = np.array(res.get("max_world_rms_px", 3.0), dtype=np.float64)
    return out
