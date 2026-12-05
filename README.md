# CITY FLY: SR and FT saliency computation

Reconstructed experiment for *Research on the Application of Visual Saliency Computation in Digital Image Design: Knowledge Mapping and Technical Analysis Based on CiteSpace*.

## Status and scope
This implementation was developed anew because the original experiment scripts and pixel-level masks were unavailable. It is not a recovery of those scripts. The supplied five original posters and one modified P05 poster were used for a new computation. The manually reconstructed ROI polygons follow the author's corrected visual annotation, with geometry adjusted to fit the full-resolution sources; the modified P05 was separately annotated using the same semantic definitions. The rectangles are geometric approximations, not exact object segmentation. The reconstruction must be reviewed by the authors before publication. Results are not identical to the former manuscript and should replace rather than be presented as a reproduction of the former values. No model parameters were selected to match the old results.

## Setup (Windows/macOS/Linux)
Python 3.11+ recommended; tested with the versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python main.py --inputs inputs --output results
```

## Inputs
Place the original, unmarked images in `inputs/`, renamed as below. Do not use annotated or heatmap images. The public archive excludes the artwork pending the authors' permission; `results/input_sha256.csv` identifies the exact files used in this run. Contact the authors for access if artwork cannot be released.

| File | Subject | Original filename |
|---|---|---|
| P01.png | Logistics / FUTURE CITY | 英文4.png |
| P02.png | Emergency / FUTURE ASCENDS | 英文5.png |
| P03.png | Transport / FUTURE IN REACH | 英文1.png |
| P04.png | Agriculture / FUTURE GROWS | 英文2.png |
| P05.png | Tourism / FUTURE TOURISM | 英文3.png |
| P05-modified.png | Modified tourism poster | 修改后 优化后.png |

## Computational protocol
1. Decode color images using OpenCV, resize to 682 × 1024 pixels (width × height) using area interpolation, as specified in the manuscript. This resizes images directly, including the tourism images with a slightly different aspect ratio.
2. SR: grayscale [0,1], area resize to 64 × 64, 2D FFT, log amplitude with floor 1e-12, subtract a 3 × 3 mean-filtered log spectrum, reconstruct from the spectral residual and original phase using inverse FFT and squared magnitude. Smooth with a 9 × 9 Gaussian (sigma=2.5) and bilinearly resize to the evaluation dimensions. Filters use REFLECT_101 borders.
3. FT: convert BGR float32 [0,1] to CIELab, compute the unfiltered global Lab mean, Gaussian-smooth the Lab array with a 5 × 5 kernel (OpenCV sigma=0 default), and calculate Euclidean distance to the mean. This is an explicitly documented implementation choice following the core FT principle.
4. ROI: fill polygons from normalized coordinates in `roi_coordinates.json`, rounded to pixel coordinates using [W-1, H-1]. R1 is the horizontal main title strip (including logo), R2 the aircraft envelope, R3 the union of upper/lower selected data panels. Subtract R1 from R2, then both R1 and R2 from R3; other pixels are not assigned to an ROI. Use the same masks for SR and FT. New masks for modified P05 reflect its changed layout.
5. For each map S and binary mask B, compute E = mean(S[B]) / mean(S). Use raw nonnegative floating-point responses without min-max rescaling. Title priority requires E(R1) > max(E(R2), E(R3)); the margin is their difference. Use unrounded values for decisions. A positive margin is only a computational proxy, not evidence of human fixations.
6. Aggregate the five original images with the sample standard deviation (ddof=1); exclude the modified image from aggregate statistics. No hypothesis tests are claimed for the five-image sample.

## Outputs
- `computed_results.csv`: all 36 ROI rows, area fraction, saliency fraction, E, title margin and priority.
- `input_sha256.csv`: input provenance.
- `masks/`: binary ROI masks (generated locally).
- `figure5_roi.png` through `figure9_optimization.png`: regenerated figures. The supplied public package includes only numerical outputs and aggregate charts, not poster-bearing figures; running locally regenerates all figures.

## Reference algorithms
- Hou, X. and Zhang, L. (2007). Saliency Detection: A Spectral Residual Approach. DOI: https://doi.org/10.1109/CVPR.2007.383267
- Achanta, R., Hemami, S. S., Estrada, F. J., and Süsstrunk, S. (2009). Frequency-tuned Salient Region Detection. DOI: https://doi.org/10.1109/CVPR.2009.5206596

## Publication
The code is prepared for a public repository. Select a software license with the authors before publishing (e.g., MIT). The artwork is not licensed by this README. A repository link must be added to the manuscript only after the actual repository is accessible.
