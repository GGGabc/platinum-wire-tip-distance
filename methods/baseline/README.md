# Six-view heatmaps and centerline candidate ranking

Run the following command from the repository root to locate both mouth landmarks and the wire tip in a microscope image.

```shell
python -m methods.baseline.predict data/images/test/P287.jpg
```

The returned `a`, `b` and `p` are `[x, y]` coordinates in original image pixels. The first two points span the mouth from top to bottom. The model assumes that the wire extends from left to right and was evaluated on 1920 × 1080 images. It estimates a tip on both sides of the mouth.

```python
from methods.baseline.predict import predict, predict_many

record = predict("data/images/test/P287.jpg")
records = predict_many(["data/images/test/P286.jpg", "data/images/test/P287.jpg"])
```

Six views contribute five heatmap peaks each. The ranker compares these 30 candidates and the six-view consensus using native-resolution evidence from curved bright and dark ridges. The frozen rule combines the selected boosted classifier, agreement between views and a penalty for tracks that pass outside the aperture. It keeps the consensus when the winning candidate lies within 12 px of it or its score advantage is below 0.04. The returned `center` is the selected candidate's classifier probability. `local_relative_views` counts views with a peak within 38 px whose strength reaches half of the strongest peak in that view.

## Dependencies

A single environment with PyTorch, OpenCV, NumPy, SciPy and Pillow supports both entry points. For an existing two-environment setup, run the code with the SciPy, Pillow and NumPy interpreter and set `PLATINUM_HEAT_PYTHON` to the interpreter containing PyTorch, OpenCV and NumPy. In that mode `predict_many` starts one heatmap worker for the whole batch.

## Frozen weights

| File | SHA-256 |
| --- | --- |
| `weights/heatmap.pt` | `0fe949bc5fa3f91fb4fcc870cba8a02d9e9b6fa723b0d150b5c98880b2502d1a` |
| `weights/boosted_ranker.npz` | `2004c1afa040065bf01467cc4342d9966c8d0583506c9f5ac1ddfb487e8109a1` |

The ranker archive stores the numeric split thresholds, child pointers, feature indices and leaf values from the selected 115-tree histogram gradient boosting model. The public loader uses NumPy with pickle disabled. The heatmap checkpoint loads in PyTorch's weights-only mode.
