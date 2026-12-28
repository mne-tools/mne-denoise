# ZapLine

ZapLine combines period-locked smoothing with DSS to remove power-line noise
and its harmonics {footcite:p}`decheveigne2020_zapline`. The adaptive path
extends this workflow with frequency detection, segmentation, and
per-segment quality checks in the ZapLine-plus direction
{footcite:p}`klug_kloosterman2022_zapline_plus`.

## Usage

```python
from mne_denoise.zapline import ZapLine

model = ZapLine(sfreq=1000.0, line_freq=50.0, n_select="auto")
clean = model.fit_transform(raw)
```

## Key points

- line_freq is the fundamental in hertz; n_harmonics controls the targets in
  the line-noise bias.
- n_select is a component count or "auto", not a percentage of removed power.
  nfft, rank, nkeep, and reg affect the fitted DSS operation.
- Standard mode uses a fitted operator with fit/transform. Adaptive mode
  requires fit_transform because filters are fitted per segment. It chooses the
  number of components in each segment and does not use an integer n_select.
- In adaptive mode, line_freq=None enables configured frequency detection;
  segmentation, local peak refinement, spectral QA, and optional hybrid cleanup
  are controlled by adaptive_params.
- NumPy input is (n_channels, n_times) or
  (n_epochs, n_channels, n_times). MNE Raw, Epochs, and Evoked inputs are
  supported and copied. Input has to be real and free of NaN.
- Epochs need not follow each other in time. Each one is smoothed, projected on
  the line frequency, and checked for the line separately. Epochs of 2 s or more
  work best: see [Short epochs](#short-epochs).
- Bad channels are cleaned like the others and influence the filters. Leave
  them out of the input if they are much noisier than the rest.

A reduction at the line frequency can also attenuate an overlapping neural
rhythm. Inspect the fitted component and segment diagnostics. In adaptive mode,
`segment_results_` lists for every segment the number of components
(`n_selected`), the refined frequency (`fine_freq`), and the last spectral check
(`qa_status`): "ok", "weak" if a line is still visible, or "strong" if a notch
appeared in its place. This check comes before the notch of `hybrid_fallback`.

## Differences from NoiseTools

ZapLine follows `nt_zapline`, but its results are not identical. The changes that
matter most are:

- The smoother is centred on each sample. `nt_zapline` averages over the
  preceding line period by default, which delays the smooth part. The
  difference to the data then contains more slow activity, and more of it is
  removed with the line.
- The line is measured at its exact frequency. `nt_zapline` uses one FFT bin at
  or near it. When the line lies between two bins, more brain activity is
  removed with a strong line.
- Blocks last 2 s at every sampling rate, unless nfft is given. `nt_zapline`
  uses 512 samples. Shorter blocks follow a line better whose strength or
  frequency changes, and longer blocks separate a weak, steady line better from
  the brain activity around it. If there is strong activity within about 0.5 Hz of the line, for
  example a second device, try a longer nfft.

The first and last block, the averaging over blocks, and the automatic count
differ as well.

## Number of removed components

ZapLine splits the data into a part smoothed over one line period and a
residual, and removes DSS components from the residual only. The smooth part
holds almost nothing of a line at `line_freq`. The residual also holds roughly
half or more of the amplitude of all activity above 0.6 times the line frequency,
and about a tenth or less below a quarter of it, so each removed component lowers
broadband power in its spatial direction as well as the line.

In standard mode, `n_select="auto"` works in three steps:

1. It checks whether there is a line. The fundamental has to stand out by at
   least 1 dB in the channel-mean spectrum, or any harmonic on a single
   channel, and by more than is likely by chance. The peak also has to be
   narrow: one that slopes off over a few Hz is taken for a brain rhythm. If no
   line is found, nothing is removed, otherwise at least one component.
2. It removes components one by one until the fundamental is no longer visible
   in the channel-mean spectrum, and no channel has a peak of 10 dB or more at
   any harmonic.
3. Smaller peaks on single channels are weaker evidence. As long as they are
   visible, it removes more components, but not more than the DSS scores
   (`eigenvalues_`) suggest. This number is the larger of two counts: the scores
   that stand out as outliers (`threshold`), and the scores above the largest
   drop between consecutive scores (`knee_rel_floor`, `knee_min_ratio`). A
   brain rhythm around the line can have a high score too, so the last
   components are not counted if less than half of their power at the harmonics
   is narrow enough for a line. A message at the INFO level tells when such a
   peak is left.

If the line stays visible for every number of components, the number from the
scores is used, and at least one. The fitted number is `n_removed_`. A warning
is given when

- the line stays visible,
- more than half of the components are removed, or
- a broad peak at the line frequency is kept because it looks like a rhythm.

These checks are heuristics that were tuned on simulated and recorded data. A
rhythm less than about 3 Hz wide (at half its height) and centred on the line
frequency can be taken for a line. A line that is more than about 1 Hz wide,
because its strength or frequency changes quickly, can be taken for a rhythm. The
same holds for a line that is switched on and off several times per second or for
a fraction of a second at a time. Give `n_select` as a number when you know
better.

Adaptive mode starts each segment with this count, limited to `max_prop` of the
channels. It then checks the cleaned spectrum up to five times and changes the
count while the line is still visible or a notch appears in its place. The count
can then exceed `max_prop`, but does not go below `min_remove`. A warning tells in
how many segments a line is left.

The automatic count expects the line within about 0.2 Hz of `line_freq`. When
the frequency is not known this well, use adaptive mode with `line_freq=None`.
Its search covers `fmin` to `fmax` (17 to 99 Hz) in the channel-mean spectrum,
so it does not find a line that only a few channels have. If only a harmonic
stands out in this range, it is cleaned as a line of its own.

Removing a component costs a similar amount of brain activity whether the line
is strong or weak. For a line that is barely visible, this cost can be larger
than the line itself. Use `line_bandwidth` in this case, or leave the line in if
the analysis does not include its frequency.

## Short epochs

The shorter the epochs, the wider the frequency bins, and the less a line differs
from a brain rhythm. In epochs of 1 s, a rhythm has to be about 3.5 Hz wide to be
recognised. In shorter ones, a rhythm around the line frequency, such as gamma
activity, is mostly taken for a line, and components are removed that hold brain
activity: give `n_select` as a number there. Weak lines are
also found less often. Where possible, clean the continuous recording before
epoching, or fit ZapLine on it and apply `transform` to the epochs.

## Adaptive parameters

`adaptive_params` is a dictionary. Unknown names give a warning.

| Name | Default | Meaning |
| --- | --- | --- |
| `fmin`, `fmax` | 17, 99 | Search range in Hz when `line_freq=None` |
| `process_harmonics` | False | Clean visible harmonics in passes of their own |
| `max_harmonics` | None | Highest number of such harmonics |
| `min_chunk_len` | 30 | Shortest segment in seconds |
| `hybrid_fallback` | False | Apply a notch filter where the line stays visible, unless the filter lowers the power around it by more than 3 dB |
| `n_remove_params` | {} | `sigma`: outlier threshold (default `threshold`); `min_remove`: fewest components in a segment with a line (1); `max_prop`: largest part of the channels to start with (0.2) |
| `qa_params` | {} | `min_sigma` (2.5) and `max_sigma` (4): range of the outlier threshold; `freq_detect_mult_fine` (2): tolerance as a multiple of the spectral variability; `max_prop_above_upper` and `max_prop_below_lower` (0.005): tolerated part of the bins above and below |

The segments follow changes in the spatial pattern of the line. For a line with
a stable pattern and few sources, standard mode gives similar results with less
computation. With many sources, adaptive mode can stop with fewer components.

## Line noise from many sources

When each sensor picks up its own line noise, for example through poor
contacts, the line spreads over many DSS components with similar scores:
several large `eigenvalues_` that decay smoothly instead of one or two that
stand out. ZapLine then needs most components to remove the line and lowers
broadband power accordingly. Check `n_removed_` against the number of
channels; to bound the broadband cost, set `n_select` to a small count and
remove what is left channel by channel with
{class}`~mne_denoise.spectrum_interpolation.SpectrumInterpolation` or a notch
filter.

## Subtracting only the line band

The removed components also carry broadband activity, so subtracting them
whole can raise power away from the line on single channels. With
`line_bandwidth`, an mne-denoise extension, only their part within
`line_bandwidth` Hz of each targeted harmonic is subtracted, and the spectrum
outside these bands stays as it is. A band narrower than the frequency resolution
of the data (one over their length) is widened to the closest frequency bin:

```python
model = ZapLine(sfreq=200.0, line_freq=60.0, line_bandwidth=1.0)  # 59-61 Hz
```

ZapLine selects the same components as without it. For a steady line this keeps
much more of the other activity. A line broader than the band, for example one
that is switched on and off, is removed less completely. On short inputs, or epochs
that are not contiguous, part of the line falls outside the band and is not
removed; apply it to the continuous recording before epoching. In adaptive mode
the band is cut from the sum of all segments. If the line is only present in some
of them, a narrow band spreads part of the subtraction into the others.

## References

```{footbibliography}
```
