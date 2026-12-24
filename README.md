# 3D Reconstruction from Smartphone Photos

Turns a handful of phone photos into a coloured 3D point cloud, using classic multi-view geometry written from scratch with NumPy (no COLMAP).

**Read the interactive article:** [med05g.github.io/research/3d-reconstruction](https://med05g.github.io/research/3d-reconstruction/). It explains every step with live figures and a 3D viewer of all the scenes.

![A photo of the armchair and its reconstructed point cloud](docs/preview.jpg)

## How it works

1. **Calibrate** the phone camera with chessboard photos (Zhang's method) → camera matrix K and lens distortion
2. **Undistort** every photo and find **SIFT** features, matched with a ratio test and a mutual check
3. **Fundamental matrix** with the normalized 8-point algorithm inside **RANSAC**
4. **Essential matrix** E = KᵀFK → 4 possible poses → keep the one with the points in front of both cameras
5. **Mid-point triangulation** of every match
6. **Chain photo pairs** with enough baseline (≥ 4°) and **merge** them with a similarity transform inside a second RANSAC
7. **Bundle adjustment** refines all cameras and points together (SciPy `least_squares`, Huber loss)
8. Remove outliers, colour the points and save a **PLY** file

![Matches between two photos, green = kept by RANSAC](docs/matches.jpg)

## Results

| Scene | Photos used | 3D points | Error before → after bundle adjustment |
|---|---:|---:|---:|
| Armchair | 13 / 13 | 19,006 | 8.00 → 0.45 px |
| Book stack | 13 / 17 | 8,726 | 9.55 → 0.50 px |
| Statue | 35 / 43 | 31,058 | 14.18 → 0.48 px |
| Bookshelf | 17 / 43 | 17,764 | 4.72 → 0.70 px |
| Wooden chair | 10 / 11 | 5,175 | 6.29 → 0.45 px |
| Books on table | 11 / 11 | 4,607 | 13.82 → 0.41 px |
| Concrete box | 17 / 19 | 9,274 | 22.05 → 0.65 px |

The point clouds are in [`results/`](results). Open them in MeshLab or CloudCompare, or at [3dviewer.net](https://3dviewer.net).

![Reprojection before and after bundle adjustment](docs/bundle_adjustment.jpg)

## Run it

```bash
pip install -r requirements.txt

# try it on the sample photos (uses my phone's calibration in camera.npz)
python reconstruct.py camera.npz sample_data/wooden_chair out_wooden_chair
```

With your own phone:

```bash
python calibrate.py path/to/chessboard_photos          # → camera.npz
python reconstruct.py camera.npz path/to/scene_photos out_scene
```

Tips: use the same phone, lens (1×) and orientation for the chessboard and the scene. Take the scene photos in order while walking around the object, with plenty of overlap.

Each run writes `point_cloud.ply`, a `report.txt` and one image per step (`01_undistortion` … `08_point_cloud_views`) to the output folder.

## Files

```
calibrate.py      camera calibration → camera.npz
reconstruct.py    the full reconstruction pipeline
camera.npz        calibration of my iPhone (1200 × 1600)
sample_data/      11 photos of a wooden chair to try it
results/          the 7 point clouds as PLY files
docs/             images for this README
```

---

Mohamed El Fellahi · [3D Computer Vision](https://cv.inf.elte.hu/index.php/education/3d-computer-vision/), ELTE Faculty of Informatics · Built with OpenCV, NumPy and SciPy
