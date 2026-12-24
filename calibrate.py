"""
Camera calibration from chessboard photos (Zhang's method, via OpenCV).

Finds the chessboard corners in every photo, estimates the camera matrix K
and one radial distortion coefficient (k1), and saves them to camera.npz
for reconstruct.py.

Usage:
    python calibrate.py Chess
    python calibrate.py Chess --pattern 9x6 --out camera.npz
"""
import argparse
import os

import cv2
import numpy as np

MAX_SIDE = 1600  # working resolution: the longer image side, in pixels


def load_image(path):
    """Read a photo and shrink it so its longer side is at most MAX_SIDE."""
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def make_board_points(pattern):
    """3D corner positions of a flat chessboard (Z = 0), 1 unit = 1 square."""
    pts = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    pts[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    return pts


def find_corners(gray, pattern):
    """Find the inner chessboard corners and refine them to sub-pixel accuracy."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def main():
    parser = argparse.ArgumentParser(description="Calibrate a camera from chessboard photos.")
    parser.add_argument("folder", help="folder with the chessboard photos")
    parser.add_argument("--pattern", default="9x6", help="inner corners per row x column (default 9x6)")
    parser.add_argument("--out", default="camera.npz", help="output file (default camera.npz)")
    parser.add_argument("--vis", default="calib_vis", help="folder for the corner images (default calib_vis)")
    args = parser.parse_args()

    pattern = tuple(int(v) for v in args.pattern.lower().split("x"))
    os.makedirs(args.vis, exist_ok=True)

    board = make_board_points(pattern)
    obj_points, img_points = [], []
    first_img = None
    size = None

    for name in sorted(os.listdir(args.folder)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = load_image(os.path.join(args.folder, name))
        if img is None:
            print(name, "cannot be read, skipped")
            continue
        h, w = img.shape[:2]
        if size is None:
            size = (w, h)
        if (w, h) != size:
            print(name, "skipped (different orientation)")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = find_corners(gray, pattern)
        if corners is None:
            print(name, "no chessboard found")
            continue

        print(name, "ok")
        obj_points.append(board)
        img_points.append(corners)
        if first_img is None:
            first_img = img

        vis = img.copy()
        cv2.drawChessboardCorners(vis, pattern, corners, True)
        cv2.imwrite(os.path.join(args.vis, f"corners_{len(obj_points):02d}.jpg"), vis)

    if len(obj_points) < 3:
        raise SystemExit(f"Need at least 3 photos with a detected chessboard, found {len(obj_points)}.")

    # estimate K and k1 only: the other distortion terms overfit when the
    # board does not reach the image corners
    flags = cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, size, None, None, flags=flags)
    print("\nused", len(obj_points), "photos, RMS error:", round(rms, 3), "px")
    print("K =\n", K.round(1))
    print("dist =", dist.ravel().round(4))

    for i in range(len(obj_points)):
        projected, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], K, dist)
        diff = projected.reshape(-1, 2) - img_points[i].reshape(-1, 2)
        error = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))
        print(f"photo {i + 1}: {error:.3f} px")

    undistorted = cv2.undistort(first_img, K, dist, None, K)
    cv2.imwrite(os.path.join(args.vis, "undistortion.jpg"), np.hstack([first_img, undistorted]))

    np.savez(args.out, K=K, dist=dist, image_size=np.array(size), rms=rms)
    print("saved", args.out)


if __name__ == "__main__":
    main()
