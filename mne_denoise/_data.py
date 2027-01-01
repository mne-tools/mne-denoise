"""Array and MNE data-boundary helpers."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from . import _mne
from ._logging import logger


def _mne_instance_types() -> tuple[type, ...]:
    """Return supported MNE instance types when MNE-Python is available."""
    if _mne.mne is None:
        return ()

    return _mne.mne.io.BaseRaw, _mne.mne.BaseEpochs, _mne.mne.Evoked


def _get_homogeneous_picks(
    inst: Any, auto_pick: bool | str = "auto", picks: Any = None
) -> np.ndarray | None:
    """Choose one homogeneous data channel type from an MNE object."""
    mne_types = _mne_instance_types()
    if not isinstance(inst, mne_types):
        return None

    indices_by_type = _mne.mne.channel_indices_by_type(
        inst.info, picks=picks, exclude=()
    )
    priority = ("mag", "grad", "eeg")
    present_types = [
        ch_type for ch_type in priority if len(indices_by_type[ch_type]) > 0
    ]
    best_type = present_types[0] if present_types else None
    best_picks = (
        np.asarray(indices_by_type[best_type], dtype=int)
        if best_type is not None
        else None
    )

    if len(present_types) > 1:
        msg = (
            f"Found multiple data channel types {present_types} in the object. "
            "MNE-Denoise estimators should be fitted on a single homogeneous channel type. "
            "Please use `inst.pick()` or `inst.pick_types()` to select a single data channel type before fitting."
        )
        if auto_pick == "auto" or auto_pick is True:
            msg += f" Automatically picking '{best_type}'."
            warnings.warn(msg, UserWarning, stacklevel=2)
        else:
            raise ValueError(msg)

    if picks is not None and len(present_types) < 2:
        best_picks = np.array(sum(indices_by_type.values(), []), dtype=int)
        if best_picks.size == 0:
            raise ValueError(f"picks={picks!r} selects no channels in the data.")
        return best_picks

    if best_picks is None or len(best_picks) == len(inst.ch_names):
        return None

    logger.debug(
        "Auto-picking %d/%d %s channels and preserving other channels.",
        len(best_picks),
        len(inst.ch_names),
        best_type,
    )
    return best_picks


def _resolve_mne_picks(
    inst: Any,
    ch_names: list[str] | None,
    auto_pick: bool | str,
    exclude_bads: bool,
    user_picks: Any = None,
) -> np.ndarray | None:
    """Resolve the channel-selection policy for an MNE instance."""
    if ch_names is not None:
        return _mne.mne.pick_channels(
            inst.ch_names,
            include=ch_names,
            ordered=True,
        )

    if auto_pick == "data":
        picks = _mne.mne.pick_types(
            inst.info,
            meg=True,
            ref_meg=False,
            eeg=True,
            seeg=True,
            ecog=True,
            dbs=True,
            fnirs=True,
            csd=True,
            exclude=(),
        )
        if picks.size == 0:
            raise ValueError("No data channels found for joint decomposition")
    elif auto_pick is not False:
        picks = _get_homogeneous_picks(inst, auto_pick, user_picks)
    else:
        picks = None

    if not exclude_bads:
        return picks

    candidate_picks = (
        np.arange(len(inst.ch_names), dtype=int)
        if picks is None
        else np.asarray(picks, dtype=int)
    )
    candidate_names = [inst.ch_names[pick] for pick in candidate_picks]
    picks = np.asarray(
        _mne.mne.pick_channels(
            inst.ch_names,
            include=candidate_names,
            exclude=inst.info["bads"],
            ordered=True,
        ),
        dtype=int,
    )
    if picks.size == 0:
        raise ValueError("No good data channels remain after excluding bads")
    return picks


def epochs_to_continuous(data: np.ndarray) -> np.ndarray:
    """Convert epoch-major data to channel-first continuous data.

    Parameters
    ----------
    data : ndarray, shape (n_channels, n_times) or (n_epochs, n_channels, n_times)
        Two-dimensional input is returned unchanged; three-dimensional input is
        concatenated epoch-by-epoch along time.

    Returns
    -------
    continuous : ndarray
        Channel-first data.
    """
    data = np.asarray(data)
    if data.ndim == 2:
        return data
    if data.ndim != 3:
        raise ValueError(f"data must be 2D or 3D, got {data.ndim}D")
    return data.transpose(1, 0, 2).reshape(data.shape[1], -1)


def continuous_to_epochs(continuous: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Convert channel-first continuous data to an original epoch layout.

    Parameters
    ----------
    continuous : ndarray, shape (n_channels, n_samples)
        Continuous data.
    shape : tuple
        Target shape, either 2-D or (n_epochs, n_channels, n_times).

    Returns
    -------
    epoched : ndarray
        Data in the requested epoch-major shape.
    """
    if len(shape) == 2:
        return continuous
    if len(shape) != 3:
        raise ValueError(f"shape must have 2 or 3 entries, got {len(shape)}")
    n_epochs, n_channels, n_times = shape
    if continuous.ndim != 2:
        raise ValueError(f"continuous must be 2D, got {continuous.ndim}D")
    if continuous.shape[0] != n_channels:
        raise ValueError(
            f"continuous has {continuous.shape[0]} channels but target shape "
            f"expects {n_channels}"
        )
    expected_samples = n_epochs * n_times
    if continuous.shape[1] != expected_samples:
        raise ValueError(
            f"continuous has {continuous.shape[1]} samples but target shape "
            f"expects {expected_samples}"
        )
    return continuous.reshape(n_channels, n_epochs, n_times).transpose(1, 0, 2)


def extract_data_from_mne(
    X: Any,
    ch_names: list[str] | None = None,
    auto_pick: bool | str = True,
    concatenate_epochs: bool = False,
    channel_first_epochs: bool = False,
    exclude_bads: bool = False,
    picks: Any = None,
) -> tuple[np.ndarray, float | None, str, Any, np.ndarray | None, list[str] | None]:
    """Extract data, sampling frequency, and channel metadata.

    Parameters
    ----------
    X : Raw | Epochs | Evoked | array
        Input data.
    ch_names : list of str | None, default=None
        Explicit MNE channels to extract.
    auto_pick : bool or "data", default=True
        MNE channel-selection policy: one homogeneous type, all supported data
        channels ("data"), or every channel when False.
    concatenate_epochs : bool, default=False
        Concatenate epoch-major data along time.
    channel_first_epochs : bool, default=False
        Return MNE Epochs as (n_channels, n_times, n_epochs).
    exclude_bads : bool, default=False
        Exclude MNE bad channels from automatic selection.
    picks : str, list, or None, default=None
        MNE channels to choose from; None means all. Ignored if ch_names is given.

    Returns
    -------
    data : ndarray
        Extracted data. Epochs use their standard layout unless one of the epoch
        conversion options is selected.
    sfreq : float or None
        Sampling frequency.
    mne_type : {"raw", "epochs", "evoked", "array"}
        Detected input type.
    orig_inst : MNE object or None
        Original object for reconstruction.
    picks : ndarray or None
        Selected channel indices.
    extracted_ch_names : list of str or None
        Selected channel names.

    Raises
    ------
    ValueError
        If incompatible epoch options or an unsupported array shape is supplied.
    """
    sfreq = None
    mne_type = "array"
    orig_inst = None
    extracted_ch_names = None

    if concatenate_epochs and channel_first_epochs:
        raise ValueError(
            "concatenate_epochs and channel_first_epochs cannot both be True"
        )

    mne_types = _mne_instance_types()
    if isinstance(X, mne_types):
        if isinstance(X, mne_types[1]):
            mne_type = "epochs"
        elif isinstance(X, mne_types[2]):
            mne_type = "evoked"
        else:
            mne_type = "raw"

        orig_inst = X
        sfreq = X.info["sfreq"]
        picks = _resolve_mne_picks(X, ch_names, auto_pick, exclude_bads, picks)
        if picks is None:
            data = X.get_data()
            extracted_ch_names = X.ch_names.copy()
        else:
            data = X.get_data(picks=picks)
            extracted_ch_names = [X.ch_names[p] for p in picks]
    else:
        if _mne.mne is None and hasattr(X, "get_data") and hasattr(X, "info"):
            _mne.require_mne("MNE data input support")
        # Assume array
        picks = None
        data = np.asarray(X)

    if data.ndim not in (2, 3):
        if isinstance(X, np.ndarray):
            raise ValueError(f"Data must be 2D or 3D, got {data.ndim}D")
        raise TypeError(f"Unsupported input type: {type(X)}")
    if concatenate_epochs and data.ndim == 3:
        data = epochs_to_continuous(data)
    elif channel_first_epochs and mne_type == "epochs":
        data = np.transpose(data, (1, 2, 0))

    return data, sfreq, mne_type, orig_inst, picks, extracted_ch_names


def reconstruct_mne_object(
    data: np.ndarray,
    orig_inst: Any,
    mne_type: str,
    picks: np.ndarray | None = None,
) -> Any:
    """Insert processed data into a copy of an MNE object.

    Parameters
    ----------
    data : ndarray
        Processed selected-channel data.
    orig_inst : MNE object
        Input object used as the reconstruction template.
    mne_type : str
        Type returned by extract_data_from_mne.
    picks : ndarray of int | None, default=None
        Channels receiving data; None replaces all channels.

    Returns
    -------
    out : MNE object or ndarray
        Reconstructed copy, or data unchanged for array input.
    """
    if mne_type == "array" or orig_inst is None:
        return data

    if _mne.mne is None:
        _mne.require_mne("MNE object reconstruction")

    if mne_type == "evoked":
        out = orig_inst.copy()
        target = out.data
    elif mne_type in ("raw", "epochs"):
        out = orig_inst.copy().load_data()
        target = out._data
    else:
        return data

    if picks is None:
        if target.shape != data.shape:
            raise ValueError(
                f"Processed data shape {data.shape} does not match {mne_type} "
                f"shape {target.shape}"
            )
        target[...] = data
    elif mne_type == "epochs":
        target[:, picks, :] = data
    else:
        target[picks, :] = data

    return out
