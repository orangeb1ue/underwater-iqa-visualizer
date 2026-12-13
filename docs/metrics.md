# Metric definitions and checks

This page specifies how to reproduce the two CPU scores. Both take unsigned 8-bit RGB, assume sRGB, and operate on the input grid. The viewer requires at least 8 × 8 pixels. Each image is scored independently.

**Compatibility.** Recompute both metrics before comparing results with [the initial commit](https://github.com/orangeb1ue/underwater-iqa-visualizer/tree/e4b2f198b74d981869602dcae30880b466294f7f). The old UCIQE used encoded Lab offsets and a relative dispersion term. The old UIQM mixed trimmed means with untrimmed deviations, omitted one retained sample, and used a different contrast calculation. No scalar conversion recovers the new results.

## UCIQE

[Yang and Sowmya, IEEE TIP (2015), §IV-B, Eq. 14](https://doi.org/10.1109/TIP.2015.2491020) weight chroma dispersion, lightness contrast and mean saturation.

```text
C = hypot(a*, b*)
UCIQE = 0.4680 SD(C) + 0.2745 ΔL + 0.2576 mean(S)
```

- Use scikit-image's floating-point CIELAB conversion (D65, 2°). `L*` spans 0–100. The two chromatic coordinates are signed. Set chroma to zero for equal RGB channels to remove matrix roundoff on the neutral axis.
- SD uses the population denominator. For ΔL, subtract the mean of the darkest 1% from that of the brightest 1%. Each tail has max(1, round(N/100)) pixels, with ties rounded to even.
- Use `S = C/L*` and set S to zero at black. This ratio can be sensitive to dark pixels. The result has no unit-interval normalization.

The paper describes the two tails. We follow [Chen's implementation](https://github.com/xueleichen/PSNR-SSIM-UCIQE-UIQM-Python/blob/a5913356e54db4ace17cbc1398348d14726e21b0/nevaluate.py#L17-L48) for tail means and saturation. [Wang's MATLAB implementation](https://github.com/paulwong16/UCIQE/blob/85a7fd9361f6f80ff06cce96d3c347e476af5787/UCIQE.m#L23-L40) also uses C/L* but takes the full lightness range. A single extreme pixel may therefore have different effects.

## UIQM

[Panetta, Gao and Agaian, IEEE JOE (2016), §III, Eqs. 1–10](https://doi.org/10.1109/JOE.2015.2469915) combine color, edge sharpness and intensity contrast. This implementation uses the general-purpose weights.

```text
UIQM = 0.0282 UICM + 0.2953 UISM + 3.5753 UIConM
```

| Term | Computation in this repository |
| --- | --- |
| UICM | Form signed RG = R − G and YB = (R + G)/2 − B in 0–255 channel units. For each sorted vector remove ceil(0.1N) low and floor(0.1N) high samples. Use the retained population for both moments. Combine −0.0268 times the norm of the means with +0.1586 times the norm of the standard deviations. |
| UISM | Per channel, multiply scikit-image's normalized Sobel magnitude (reflected boundary) by the original 8-bit intensity and round to the nearest integer. Compute twice the block mean of ln(max/min), flooring both extrema at one. Combine RGB terms with 0.299, 0.587 and 0.114. |
| UIConM | Apply signed logAMEE to scikit-image grayscale intensity in [0,1]. The PLIP parameter is 1026. Equal-intensity blocks contribute zero, including black blocks. |

Both spatial terms use nonoverlapping 8 × 8 blocks, counting each partial boundary block once. For intensity maximum h, minimum l and block count B, the contrast calculation is

```text
d = 1026 (h − l) / (1026 − l)
a = h + l − hl / 1026
m = d/a  if a > 0, otherwise 0
t = sum over blocks of m ln(m), taking 0 ln(0) = 0
UIConM = 1026 [1 − (1 − t/1026)^(1/B)]
```

This signed term is nonpositive. The implementation uses log1p and expm1 to preserve small magnitudes. The [underwater restoration review](https://doi.org/10.1049/ipr2.12041) reproduces the logAMEE expression in Eq. 24. Block size, edge rounding, zero handling and PLIP scaling follow [Chen's numerical conventions](https://github.com/xueleichen/PSNR-SSIM-UCIQE-UIQM-Python/blob/a5913356e54db4ace17cbc1398348d14726e21b0/nevaluate.py#L49-L170). We promote RGB before arithmetic and use explicit lower and upper trim counts. [Owen718's baseline](https://github.com/Owen718/Image-quality-measure-method/blob/f7af5899ea2ba247311cfca203b222f39c1de451/uqim_utils.py) instead uses 0.144 for blue, 10-pixel blocks and an RGB extrema ratio. Its one-based lower summation index skips one extra sample when used as a Python slice.

## Validation boundary

[Tests](../tests/test_metrics.py) check analytically tractable neutral and primary colors, unequal tails, trimmed constants, saturated channels, partial blocks and the black limit. A separate scalar calculation uses sorted lightness values, Python statistics, SciPy directional derivatives, explicit block loops and direct PLIP powers. The scalar checks share the Lab conversion with the implementation. Primary-color checks constrain that conversion separately.

These checks validate the conventions above. The linked implementations differ and serve as references, with no claim of bitwise equivalence to the paper authors' software or of agreement with human ratings.
