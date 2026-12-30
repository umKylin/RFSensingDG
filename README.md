# RFSensingDG

Visualize aggregated RF gait evidence for C0 and C5 on a shared 3D walking template. The figure compares RSSI matching, the model without MASS, and the full model across nine 200 ms windows.

## Run

From the repository root, use Python 3.11 or 3.12.

```sh
python -m pip install -r requirements.txt
python plot.py
```

The script writes `figures/RF-gait.pdf` and `figures/RF-gait.svg`.

## Inputs

`data/C0.npz` and `data/C5.npz` each contain an `evidence` array of shape `(2, 3, 36, 9, 3)`. The axes are travel direction, condition, RF link, time window, and evidence channel.

`renderer/walker.npz` supplies the nine poses shared by all rows.

## Reading the figure

Time is relative to the passage center. Blue indicates C0, orange-red indicates C5, and gray represents the strongest remaining competitor. A deeper color indicates a larger local lead over the next channel. All rows use the same color scale.
