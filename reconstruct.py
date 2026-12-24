"""
3D reconstruction from smartphone photos.

Pipeline (one scene):
    1. load + undistort the photos          (K and k1 from calibrate.py)
    2. SIFT features + matching              (ratio test, mutual check)
    3. fundamental matrix                    (normalized 8-point inside RANSAC)
    4. essential matrix -> 4 poses           (keep the one with points in front)
    5. mid-point triangulation
    6. chain pairs with enough baseline and merge them
                                             (similarity transform inside RANSAC)
    7. bundle adjustment                     (scipy least_squares, Huber loss)
    8. clean up, colour and save a PLY point cloud

Every step saves a picture to the output folder (01_... to 08_...).

Usage:
    python reconstruct.py camera.npz Case-5 out_case5
"""
import argparse
import os

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- settings
FEATURES = 30000        # max SIFT keypoints per image
RATIO = 0.8             # Lowe's ratio test
F_THRESHOLD = 1.5       # RANSAC inlier threshold for F (pixels)
MIN_POINT_ANGLE = 1.0   # drop points whose two rays meet at less than this (degrees)
MAX_REPROJ_ERROR = 4.0  # drop points that reproject worse than this (pixels)
MERGE_THRESHOLD = 0.05  # merge inlier threshold, as a fraction of the point's depth
MIN_BASELINE = 4.0      # a pair is good when its median ray angle reaches this (degrees)
MAX_SKIP = 6            # how many photos ahead to look for a partner
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- helpers
def save_vis(out, name, img):
    """Save a visualization as a JPG in the output folder."""
    cv2.imwrite(os.path.join(out, name + ".jpg"), img)


def add_title(img, text):
    """Write a readable title (white on a black outline) on an image."""
    cv2.putText(img, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
    cv2.putText(img, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return img


def to_homog(pts):
    """Add a 1 to every point: (u, v) -> (u, v, 1)."""
    return np.hstack([pts, np.ones((len(pts), 1))])


def project(K, R, t, X):
    """Project 3D points into an image: x = K (R X + t)."""
    uv_homog = (X @ R.T + t) @ K.T
    return uv_homog[:, :2] / uv_homog[:, 2:3]


# ---------------------------------------------------------------- 1. images
def load_images(folder, K, dist, size, out):
    """Read the photos, rotate and resize them to the calibration size, and undistort them."""
    images, names = [], []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = cv2.imread(os.path.join(folder, name))
        if img is None:
            print(name, "cannot be read, skipped")
            continue
        h, w = img.shape[:2]
        if (w > h) != (size[0] > size[1]):
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            h, w = img.shape[:2]
        if abs(w / h - size[0] / size[1]) > 0.01:
            print(name, "different aspect ratio, skipped")
            continue
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        undistorted = cv2.undistort(img, K, dist, None, K)
        if not images:
            pair_vis = np.hstack([
                add_title(img.copy(), "original"),
                add_title(undistorted.copy(), "undistorted"),
            ])
            save_vis(out, "01_undistortion", pair_vis)
        images.append(undistorted)
        names.append(name)
    print(len(images), "images loaded")
    return images, names


# ---------------------------------------------------------------- 2. features
def detect_features(images, out):
    """Find SIFT keypoints (pixel positions) and their 128-number descriptors."""
    sift = cv2.SIFT_create(nfeatures=FEATURES)
    feats = []
    for i, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps, desc = sift.detectAndCompute(gray, None)
        pts = np.float64([k.pt for k in kps])
        feats.append((pts, desc))
        vis = cv2.drawKeypoints(img, kps, None, (0, 255, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        save_vis(out, f"02_keypoints_{i:02d}", add_title(vis, f"image {i}: {len(kps)} SIFT keypoints"))
    return feats


def match_descriptors(desc1, desc2):
    """Match descriptors with the ratio test, keeping only matches found in both directions."""
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio_test(a, b):
        good = {}
        for m in matcher.knnMatch(a, b, k=2):
            if len(m) == 2 and m[0].distance < RATIO * m[1].distance:
                good[m[0].queryIdx] = m[0].trainIdx
        return good

    forward = ratio_test(desc1, desc2)
    backward = ratio_test(desc2, desc1)
    pairs = [(a, b) for a, b in forward.items() if backward.get(b) == a]
    return np.array(pairs, dtype=int).reshape(-1, 2)


# ---------------------------------------------------------------- 3. fundamental matrix
def normalize_points(pts):
    """Move the points' centre to 0 and scale them to an average distance of sqrt(2)."""
    center = pts.mean(axis=0)
    mean_dist = np.mean(np.linalg.norm(pts - center, axis=1))
    scale = np.sqrt(2) / mean_dist
    T = np.array([
        [scale, 0, -scale * center[0]],
        [0, scale, -scale * center[1]],
        [0, 0, 1],
    ])
    return to_homog(pts) @ T.T, T


def eight_point(p1, p2):
    """Normalized 8-point algorithm: solve A f = 0 with SVD, then force rank 2."""
    x1, T1 = normalize_points(p1)
    x2, T2 = normalize_points(p2)
    A = np.column_stack([
        x2[:, 0] * x1[:, 0], x2[:, 0] * x1[:, 1], x2[:, 0],
        x2[:, 1] * x1[:, 0], x2[:, 1] * x1[:, 1], x2[:, 1],
        x1[:, 0], x1[:, 1], np.ones(len(x1)),
    ])
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(F)
    F = U @ np.diag([S[0], S[1], 0]) @ Vt      # rank 2
    F = T2.T @ F @ T1                          # undo the normalization
    return F / np.linalg.norm(F)


def epipolar_distance(F, p1, p2):
    """Symmetric distance (pixels) of each match from its epipolar lines."""
    x1, x2 = to_homog(p1), to_homog(p2)
    line2 = x1 @ F.T
    line1 = x2 @ F
    num = np.abs(np.sum(line2 * x2, axis=1))
    d2 = num / np.hypot(line2[:, 0], line2[:, 1])
    d1 = num / np.hypot(line1[:, 0], line1[:, 1])
    return 0.5 * (d1 + d2)


def ransac_fundamental(p1, p2, max_iters=10000):
    """RANSAC: fit F to 8 random matches many times and keep the F most matches agree with."""
    n = len(p1)
    best_inliers = None
    it = 0
    needed = max_iters
    while it < needed:
        sample = rng.choice(n, 8, replace=False)
        F_cand = eight_point(p1[sample], p2[sample])
        inliers = epipolar_distance(F_cand, p1, p2) < F_THRESHOLD
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers
            # adaptive number of iterations, 99.9% confidence
            w8 = (inliers.sum() / n) ** 8
            if w8 >= 1:
                needed = it + 1
            elif w8 > 0:
                needed = int(min(max_iters, np.ceil(np.log(0.001) / np.log1p(-w8))))
        it += 1
    for _ in range(2):                          # refit on all inliers
        F = eight_point(p1[best_inliers], p2[best_inliers])
        best_inliers = epipolar_distance(F, p1, p2) < F_THRESHOLD
    return F, best_inliers


def draw_matches(img1, img2, p1, p2, inliers, text):
    """Two images side by side with up to 400 match lines (green = inlier, red = outlier)."""
    vis = np.hstack([img1, img2])
    w = img1.shape[1]
    for k in rng.choice(len(p1), min(400, len(p1)), replace=False):
        color = (0, 255, 0) if inliers[k] else (0, 0, 255)
        pt1 = tuple(np.int32(p1[k]))
        pt2 = tuple(np.int32(p2[k] + [w, 0]))
        cv2.line(vis, pt1, pt2, color, 1)
        cv2.circle(vis, pt1, 3, color, -1)
        cv2.circle(vis, pt2, 3, color, -1)
    return add_title(vis, text)


def draw_epipolar(img1, img2, p1, p2, F):
    """20 random matches with their epipolar lines drawn in both images."""
    vis1, vis2 = img1.copy(), img2.copy()
    w = img1.shape[1]
    for k in rng.choice(len(p1), min(20, len(p1)), replace=False):
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        l2 = F @ np.r_[p1[k], 1]
        l1 = F.T @ np.r_[p2[k], 1]
        for vis, (a, b, c), pt in ((vis2, l2, p2[k]), (vis1, l1, p1[k])):
            if abs(b) > 1e-9:
                cv2.line(vis, (0, int(-c / b)), (w, int(-(a * w + c) / b)), color, 2)
            cv2.circle(vis, tuple(np.int32(pt)), 7, color, -1)
    return np.hstack([vis1, vis2])


# ---------------------------------------------------------------- 4. essential matrix and pose
def essential_from_fundamental(F, K):
    """E = K^T F K, with its singular values forced to (s, s, 0)."""
    U, S, Vt = np.linalg.svd(K.T @ F @ K)
    s = 0.5 * (S[0] + S[1])
    return U @ np.diag([s, s, 0]) @ Vt


def decompose_essential(E):
    """Split E into the 4 possible camera poses (R, t)."""
    U, _, Vt = np.linalg.svd(E)
    W = np.array([
        [0, -1, 0],
        [1, 0, 0],
        [0, 0, 1],
    ])
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    if np.linalg.det(R1) < 0:
        R1 = -R1
    if np.linalg.det(R2) < 0:
        R2 = -R2
    t = U[:, 2]
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


# ---------------------------------------------------------------- 5. triangulation
def triangulate_midpoint(K, R, t, p1, p2):
    """
    Mid-point triangulation.

    Ray 1 = alpha * d1 (from camera 1 at the origin), ray 2 = C2 + beta * d2.
    The shortest segment between them is parallel to w = d1 x d2, so we solve
    alpha * d1 - beta * d2 + gamma * w = C2 and return the middle of that segment.
    alpha and beta are the depths in camera 1 and camera 2.
    """
    Kinv = np.linalg.inv(K)
    d1 = to_homog(p1) @ Kinv.T
    d2 = (to_homog(p2) @ Kinv.T) @ R            # ray 2 rotated into camera 1's frame
    C2 = -R.T @ t                               # centre of camera 2
    w = np.cross(d1, d2)
    A = np.stack([d1, -d2, w], axis=2)          # one 3x3 system per point
    n1 = np.linalg.norm(d1, axis=1)
    n2 = np.linalg.norm(d2, axis=1)

    # parallel rays have no solution: solve a dummy system, then reject them
    parallel = np.linalg.norm(w, axis=1) < 1e-9 * n1 * n2
    A[parallel] = np.eye(3)
    rhs = np.broadcast_to(C2, d1.shape)[..., None]
    sol = np.linalg.solve(A, rhs)[..., 0]

    alpha, beta = sol[:, 0], sol[:, 1]
    X = 0.5 * (alpha[:, None] * d1 + C2 + beta[:, None] * d2)
    alpha[parallel] = -1
    beta[parallel] = -1

    # angle between the two rays (small angle = unreliable depth)
    cos_ang = np.sum(d1 * d2, axis=1) / (n1 * n2)
    angles = np.degrees(np.arccos(np.clip(cos_ang, -1, 1)))
    return X, alpha, beta, angles


def two_view(feats, K, i, j):
    """
    Reconstruct one pair of photos: relative pose (R, t) of camera j plus 3D points.

        match -> RANSAC F -> E -> 4 poses -> triangulate each ->
        keep the pose with most points in front -> filter points
    """
    pts1, desc1 = feats[i]
    pts2, desc2 = feats[j]
    m = match_descriptors(desc1, desc2)
    if len(m) < 30:
        return None
    p1 = pts1[m[:, 0]]
    p2 = pts2[m[:, 1]]
    F, inl = ransac_fundamental(p1, p2)
    m, q1, q2 = m[inl], p1[inl], p2[inl]

    E = essential_from_fundamental(F, K)
    best = None
    for R, t in decompose_essential(E):
        X, a, b, angle = triangulate_midpoint(K, R, t, q1, q2)
        in_front = (a > 0) & (b > 0)            # cheirality test
        if best is None or in_front.sum() > best[0]:
            best = (in_front.sum(), R, t, X, in_front, angle)
    _, R, t, X, in_front, angle = best

    err1 = np.linalg.norm(project(K, np.eye(3), np.zeros(3), X) - q1, axis=1)
    err2 = np.linalg.norm(project(K, R, t, X) - q2, axis=1)
    ok = in_front & (angle > MIN_POINT_ANGLE) & (err1 < MAX_REPROJ_ERROR) & (err2 < MAX_REPROJ_ERROR)
    baseline = np.median(angle[in_front]) if in_front.any() else 0.0
    return {
        "i": i, "j": j, "F": F, "p1": p1, "p2": p2, "inl": inl,
        "R": R, "t": t, "X": X[ok], "kp1": m[ok, 0], "kp2": m[ok, 1],
        "q2": q2[ok], "err2": err2[ok], "baseline": baseline, "count": ok.sum(),
    }


# ---------------------------------------------------------------- 6. pairs and merging
def reconstruct_pairs(images, feats, K, out, report):
    """Walk along the photos; from each one, take the first later photo with a baseline of at least MIN_BASELINE."""
    pairs = []
    i = 0
    while i < len(images) - 1:
        chosen = None
        best = None
        for j in range(i + 1, min(len(images), i + 1 + MAX_SKIP)):
            r = two_view(feats, K, i, j)
            if r is None:
                continue
            if r["count"] >= 20 and (best is None or r["baseline"] > best["baseline"]):
                best = r
            if r["count"] >= 20 and r["baseline"] >= MIN_BASELINE:
                chosen = r
                break
            print(f"  pair {i}-{j}: too small baseline or too few points, trying next")
        r = chosen or best                      # fallback: the widest pair found
        if r is None:
            print(f"image {i}: no usable partner, stopping")
            break
        j = r["j"]

        match_vis = draw_matches(
            images[i], images[j], r["p1"], r["p2"], r["inl"],
            f"pair {i}-{j}: {len(r['p1'])} matches, {r['inl'].sum()} RANSAC inliers",
        )
        save_vis(out, f"03_matches_{i:02d}_{j:02d}", match_vis)

        epi_vis = draw_epipolar(images[i], images[j], r["p1"][r["inl"]], r["p2"][r["inl"]], r["F"])
        save_vis(out, f"04_epipolar_{i:02d}_{j:02d}", add_title(epi_vis, f"pair {i}-{j}: epipolar lines"))

        tri_vis = images[j].copy()
        reproj = project(K, r["R"], r["t"], r["X"])
        for pt_seen, pt_proj in zip(r["q2"], reproj):
            cv2.circle(tri_vis, tuple(np.int32(pt_seen)), 5, (0, 255, 0), 1)
            cv2.circle(tri_vis, tuple(np.int32(pt_proj)), 2, (0, 0, 255), -1)
        tri_title = f"pair {i}-{j}: {r['count']} pts, mean error {r['err2'].mean():.2f}px"
        save_vis(out, f"05_triangulation_{i:02d}_{j:02d}", add_title(tri_vis, tri_title))

        text = (
            f"pair {i}-{j}: {len(r['p1'])} matches, {r['inl'].sum()} F-inliers, "
            f"{r['count']} triangulated, baseline {r['baseline']:.1f} deg"
        )
        print(text)
        report.append(text)
        pairs.append(r)
        i = j
    return pairs


def register_points(P, Q):
    """Best similarity transform Q = s R P + t (SVD method from point registration)."""
    p_mean, q_mean = P.mean(axis=0), Q.mean(axis=0)
    Pc, Qc = P - p_mean, Q - q_mean
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:                    # a reflection, not a rotation
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    Pr = Pc @ R.T
    denom = np.sum(Pr * Pr)
    if denom < 1e-12:
        return 1.0, R, q_mean - R @ p_mean
    s = np.sum(Pr * Qc) / denom
    t = q_mean - s * R @ p_mean
    return s, R, t


def ransac_register(P, Q, camera_center, iters=2000):
    """RANSAC over register_points with 3-point samples; inlier = within MERGE_THRESHOLD of its depth."""
    depth = np.linalg.norm(Q - camera_center, axis=1)

    def get_inliers(s, R, t):
        dist = np.linalg.norm(Q - (s * P @ R.T + t), axis=1)
        return dist < MERGE_THRESHOLD * depth

    best = np.zeros(len(P), dtype=bool)
    for _ in range(iters):
        sample = rng.choice(len(P), 3, replace=False)
        s, R, t = register_points(P[sample], Q[sample])
        inl = get_inliers(s, R, t)
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 3:
        return 1.0, np.eye(3), np.zeros(3), best
    s, R, t = register_points(P[best], Q[best])
    inl = get_inliers(s, R, t)
    if inl.sum() < 3:
        return 1.0, np.eye(3), np.zeros(3), inl
    s, R, t = register_points(P[inl], Q[inl])
    return s, R, t, inl


def merge_pairs(pairs, n_images, report):
    """
    Bring every pair into camera 0's coordinates and join the points into one cloud.

    Consecutive pairs share an image; the same keypoint in that image means the
    same 3D point, which gives the correspondences for the similarity transform.
    """
    poses = {0: (np.eye(3), np.zeros(3))}
    points = []
    observations = []                           # per point: {image index: keypoint index}
    kp_to_point = [{} for _ in range(n_images)]

    def add_point(x, obs):
        observations.append(dict(obs))
        points.append(x)
        pid = len(points) - 1
        for img_idx, kp_idx in obs.items():
            kp_to_point[img_idx][kp_idx] = pid

    for p in pairs:
        i, j, X = p["i"], p["j"], p["X"]
        if i == 0:                              # the first pair defines the world frame
            poses[j] = (p["R"], p["t"])
            for x, a, b in zip(X, p["kp1"], p["kp2"]):
                add_point(x, {0: a, j: b})
            continue

        shared = [(k, kp_to_point[i][a]) for k, a in enumerate(p["kp1"]) if a in kp_to_point[i]]
        if len(shared) < 6:
            print(f"merge {i}-{j}: too few common points, stopping")
            break
        local = np.array([k for k, _ in shared])
        ids = np.array([pid for _, pid in shared])
        Ri, ti = poses[i]
        cam_center = -Ri.T @ ti
        P_shared = X[local]
        Q_shared = np.array([points[pid] for pid in ids])
        s, Rs, ts, inl = ransac_register(P_shared, Q_shared, cam_center)

        text = f"merge {i}-{j}: {len(shared)} common points, {inl.sum()} inliers, scale {s:.3f}"
        print(text)
        report.append(text)
        if inl.sum() < 5:
            break

        Rj = p["R"] @ Rs.T                      # camera j in global coordinates
        tj = s * p["t"] - Rj @ ts
        poses[j] = (Rj, tj)

        X_global = s * X @ Rs.T + ts
        good = set(local[inl].tolist())
        bad = set(local[~inl].tolist())
        for k in range(len(X)):
            a, b = p["kp1"][k], p["kp2"][k]
            if k in good:                       # existing point, now also seen in image j
                pid = kp_to_point[i][a]
                if j not in observations[pid] and b not in kp_to_point[j]:
                    observations[pid][j] = b
                    kp_to_point[j][b] = pid
            elif k not in bad and b not in kp_to_point[j]:
                add_point(X_global[k], {i: a, j: b})
    return poses, np.array(points), observations


# ---------------------------------------------------------------- 7. bundle adjustment
def flatten_observations(poses, observations, feats):
    """Turn the tracks into flat arrays: camera index, point index and 2D pixel per observation."""
    cams = sorted(poses)
    cam_map = {c: k for k, c in enumerate(cams)}
    cam_idx, pt_idx, pts_2d = [], [], []
    for pid, obs in enumerate(observations):
        for img_idx, kp_idx in obs.items():
            if img_idx in cam_map:
                cam_idx.append(cam_map[img_idx])
                pt_idx.append(pid)
                pts_2d.append(feats[img_idx][0][kp_idx])
    return cams, np.array(cam_idx), np.array(pt_idx), np.array(pts_2d)


def reprojection_errors(K, poses, cams, X, cam_idx, pt_idx, pts_2d):
    """Pixel distance between each detected keypoint and its projected 3D point."""
    errs = np.zeros(len(cam_idx))
    for k, c in enumerate(cams):
        mask = cam_idx == k
        if np.any(mask):
            R, t = poses[c]
            proj = project(K, R, t, X[pt_idx[mask]])
            errs[mask] = np.linalg.norm(proj - pts_2d[mask], axis=1)
    return errs


def rotate(points, rvecs):
    """Rotate points by Rodrigues rotation vectors (one vector per point)."""
    theta = np.linalg.norm(rvecs, axis=1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        axis = np.nan_to_num(rvecs / theta)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dot = np.sum(points * axis, axis=1)[:, None]
    return cos_t * points + sin_t * np.cross(axis, points) + dot * (1 - cos_t) * axis


def bundle_adjust(K, poses, X, cam_idx, pt_idx, pts_2d, cams, huber):
    """Refine all camera poses and 3D points together to minimize the reprojection error."""
    nc, npt = len(cams), len(X)
    rv0 = np.array([cv2.Rodrigues(poses[c][0])[0].ravel() for c in cams])
    t0 = np.array([poses[c][1] for c in cams])
    # camera 0 stays fixed as the world origin (removes the gauge freedom)
    x0 = np.hstack([np.hstack([rv0[1:], t0[1:]]).ravel(), X.ravel()])

    def unpack(x):
        cam = x[:(nc - 1) * 6].reshape(nc - 1, 6)
        rvecs = np.vstack([rv0[0], cam[:, :3]])
        tvecs = np.vstack([t0[0], cam[:, 3:]])
        pts_3d = x[(nc - 1) * 6:].reshape(npt, 3)
        return rvecs, tvecs, pts_3d

    def residuals(x):
        rvecs, tvecs, pts_3d = unpack(x)
        pts_cam = rotate(pts_3d[pt_idx], rvecs[cam_idx]) + tvecs[cam_idx]
        proj = pts_cam @ K.T
        uv = proj[:, :2] / proj[:, 2:3]
        return (uv - pts_2d).ravel()

    # each residual depends on one camera (6 numbers) and one point (3 numbers)
    sparsity = lil_matrix((2 * len(cam_idx), len(x0)), dtype=int)
    rows = np.arange(len(cam_idx))
    moving = cam_idx > 0
    for k in range(6):
        col = (cam_idx[moving] - 1) * 6 + k
        sparsity[2 * rows[moving], col] = 1
        sparsity[2 * rows[moving] + 1, col] = 1
    for k in range(3):
        col = (nc - 1) * 6 + pt_idx * 3 + k
        sparsity[2 * rows, col] = 1
        sparsity[2 * rows + 1, col] = 1

    res = least_squares(
        residuals, x0, jac_sparsity=sparsity, x_scale="jac",
        loss="huber", f_scale=huber, method="trf", max_nfev=200,
    )
    rvecs, tvecs, pts_3d = unpack(res.x)
    new_poses = {c: (cv2.Rodrigues(rvecs[k])[0], tvecs[k]) for k, c in enumerate(cams)}
    return new_poses, pts_3d


def drop_bad_points(X, observations, pt_idx, err, limit):
    """Remove every point whose worst reprojection error is above the limit."""
    worst = np.zeros(len(X))
    np.maximum.at(worst, pt_idx, err)
    keep = np.flatnonzero(worst < limit)
    return X[keep], [observations[k] for k in keep]


def run_bundle_adjustment(K, poses, X, observations, feats):
    """Four rounds of bundle adjustment, from loose to strict outlier limits."""
    cams, cam_idx, pt_idx, pts_2d = flatten_observations(poses, observations, feats)
    err = reprojection_errors(K, poses, cams, X, cam_idx, pt_idx, pts_2d)
    for limit, huber in ((50, 8), (20, 3), (6, 1), (3, 1)):
        X, observations = drop_bad_points(X, observations, pt_idx, err, limit)
        cams, cam_idx, pt_idx, pts_2d = flatten_observations(poses, observations, feats)
        poses, X = bundle_adjust(K, poses, X, cam_idx, pt_idx, pts_2d, cams, huber)
        err = reprojection_errors(K, poses, cams, X, cam_idx, pt_idx, pts_2d)
        print(f"BA round (drop > {limit}px, Huber {huber}px): {len(X)} points, mean error {err.mean():.3f}px")
    X, observations = drop_bad_points(X, observations, pt_idx, err, 2)
    return poses, X, observations


def draw_reprojection(K, poses, X, observations, feats, images, label):
    """Detected keypoints (green) vs projected 3D points (red) in the last camera."""
    cams, cam_idx, pt_idx, pts_2d = flatten_observations(poses, observations, feats)
    last_cam = cams[-1]
    sel = cam_idx == len(cams) - 1
    R, t = poses[last_cam]
    proj = project(K, R, t, X[pt_idx[sel]])
    err = np.linalg.norm(proj - pts_2d[sel], axis=1)
    vis = images[last_cam].copy()
    for pt_seen, pt_proj in zip(pts_2d[sel], proj):
        a, b = tuple(np.int32(pt_seen)), tuple(np.int32(pt_proj))
        cv2.line(vis, a, b, (0, 255, 255), 1)
        cv2.circle(vis, a, 4, (0, 255, 0), 1)
        cv2.circle(vis, b, 2, (0, 0, 255), -1)
    return add_title(vis, f"image {last_cam} {label}: mean error {err.mean():.2f}px")


# ---------------------------------------------------------------- 8. output
def point_colors(images, feats, observations):
    """Colour of each 3D point: the mean of its pixels in all images that saw it."""
    h, w = images[0].shape[:2]
    colors = np.zeros((len(observations), 3))
    for pid, obs in enumerate(observations):
        pixels = []
        for img_idx, kp_idx in obs.items():
            x, y = feats[img_idx][0][kp_idx]
            pixels.append(images[img_idx][min(int(round(y)), h - 1), min(int(round(x)), w - 1)])
        colors[pid] = np.mean(pixels, axis=0)
    return colors.astype(np.uint8)


def remove_outliers(X):
    """Statistical outlier removal: drop points far from their 10 nearest neighbours."""
    d, _ = cKDTree(X).query(X, k=11)
    mean_d = d[:, 1:].mean(axis=1)
    return mean_d < mean_d.mean() + 2 * mean_d.std()


def write_ply(path, X, colors):
    """Save the coloured point cloud as an ASCII PLY file (BGR -> RGB)."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(X)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(X, colors):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[2]} {c[1]} {c[0]}\n")


def render_cloud(X, colors, poses, yaw, pitch, W=800, H=600):
    """Draw the cloud and the camera positions from a virtual camera (for 08_point_cloud_views)."""
    center = np.median(X, axis=0)
    radius = np.percentile(np.linalg.norm(X - center, axis=1), 90)
    a, b = np.radians(yaw), np.radians(pitch)
    Ry = np.array([
        [np.cos(a), 0, np.sin(a)],
        [0, 1, 0],
        [-np.sin(a), 0, np.cos(a)],
    ])
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(b), -np.sin(b)],
        [0, np.sin(b), np.cos(b)],
    ])
    Rv = Rx @ Ry
    Kv = np.array([
        [0.9 * W, 0, W / 2],
        [0, 0.9 * W, H / 2],
        [0, 0, 1],
    ])

    def to_view(P):
        return (P - center) @ Rv.T + [0, 0, 2.5 * radius]

    img = np.full((H, W, 3), 30, dtype=np.uint8)
    V = to_view(X)
    order = np.argsort(-V[:, 2])                # far points first
    for p, c in zip(V[order], colors[order]):
        if p[2] > 0:
            u, v = (Kv @ p)[:2] / p[2]
            if 0 <= u < W - 1 and 0 <= v < H - 1:
                img[int(v):int(v) + 2, int(u):int(u) + 2] = c

    frustum_corners = [[-1, -0.75, 1.5], [1, -0.75, 1.5], [1, 0.75, 1.5], [-1, 0.75, 1.5]]
    for R, t in poses.values():
        C = -R.T @ t
        corners = [C + 0.08 * radius * (R.T @ np.array(c)) for c in frustum_corners]
        P = to_view(np.array([C] + corners))
        if np.all(P[:, 2] > 0):
            q = P @ Kv.T
            q = np.int32(q[:, :2] / q[:, 2:3])
            for k in range(1, 5):
                cv2.line(img, tuple(q[0]), tuple(q[k]), (0, 0, 255), 1)
                cv2.line(img, tuple(q[k]), tuple(q[k % 4 + 1]), (0, 0, 255), 1)
    return img


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Reconstruct a 3D point cloud from photos of one scene.")
    parser.add_argument("calib", help="camera.npz from calibrate.py")
    parser.add_argument("images", help="folder with the scene photos, in the order they were taken")
    parser.add_argument("out", help="output folder")
    args = parser.parse_args()

    out = args.out
    os.makedirs(out, exist_ok=True)
    report = []

    calib = np.load(args.calib)
    K = calib["K"]
    dist = calib["dist"]
    size = tuple(int(v) for v in calib["image_size"])

    images, names = load_images(args.images, K, dist, size, out)
    if len(images) < 2:
        raise SystemExit("Need at least 2 readable photos.")
    feats = detect_features(images, out)

    pairs = reconstruct_pairs(images, feats, K, out, report)
    if not pairs:
        raise SystemExit("No usable image pair found.")
    poses, X, observations = merge_pairs(pairs, len(images), report)
    print(len(poses), "cameras,", len(X), "points")

    cams, cam_idx, pt_idx, pts_2d = flatten_observations(poses, observations, feats)
    err_before = reprojection_errors(K, poses, cams, X, cam_idx, pt_idx, pts_2d).mean()
    save_vis(out, "06_reprojection_before_BA", draw_reprojection(K, poses, X, observations, feats, images, "before BA"))

    poses, X, observations = run_bundle_adjustment(K, poses, X, observations, feats)

    cams, cam_idx, pt_idx, pts_2d = flatten_observations(poses, observations, feats)
    err_after = reprojection_errors(K, poses, cams, X, cam_idx, pt_idx, pts_2d).mean()
    save_vis(out, "07_reprojection_after_BA", draw_reprojection(K, poses, X, observations, feats, images, "after BA"))

    colors = point_colors(images, feats, observations)
    keep = remove_outliers(X)
    X, colors = X[keep], colors[keep]
    write_ply(os.path.join(out, "point_cloud.ply"), X, colors)

    views = [
        add_title(render_cloud(X, colors, poses, yaw, pitch), name)
        for yaw, pitch, name in ((0, 0, "front"), (-45, 0, "rotated -45"), (45, 0, "rotated +45"), (0, 60, "from above"))
    ]
    save_vis(out, "08_point_cloud_views", np.vstack([np.hstack(views[:2]), np.hstack(views[2:])]))

    summary = (
        f"cameras: {len(poses)} of {len(images)}, points: {len(X)}, "
        f"reprojection error before BA {err_before:.2f}px, after BA {err_after:.2f}px"
    )
    report.append(summary)
    print(summary)
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
