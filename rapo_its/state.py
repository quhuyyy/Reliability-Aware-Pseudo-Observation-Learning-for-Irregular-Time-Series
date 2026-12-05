"""Shared mutable state: current imputation-uncertainty calibrator, fitted band scaler and
object time spans. Other modules access it as ``state.<name>``."""


# v8-S3: module-level holder for the current imputation-uncertainty calibrator.
CURRENT_CALIBRATOR = None


_CALIBRATOR_WARNED = False


# Band scaler used by the raw-flux helpers (fix9 relied on a notebook global).
band_scaler = None


# v8-S6: object time span in days, filled by MallornMTANDataset (not at import).
OBJECT_SPAN_DAYS = {}


def set_band_scaler(stats):
    """v8: register the fitted band scaler for the raw-flux export helpers."""
    global band_scaler
    band_scaler = stats
    return stats


def set_current_calibrator(calibrator):
    """v8-S3: store the calibrator (DataFrame from fit_imputation_uncertainty_calibrator)."""
    global CURRENT_CALIBRATOR, _CALIBRATOR_WARNED
    if calibrator is not None and hasattr(calibrator, "empty") and calibrator.empty:
        calibrator = None
    CURRENT_CALIBRATOR = None if calibrator is None else calibrator.copy()
    _CALIBRATOR_WARNED = False
    return CURRENT_CALIBRATOR


def get_current_calibrator():
    """v8-S3: return the current calibrator DataFrame or None."""
    return CURRENT_CALIBRATOR


def register_object_spans(frame):
    """v8-S6: record span_days = max(mjd_max - mjd_min, 1) per object (used by the
    pseudo_regime holdout to convert normalised gaps to days)."""
    if frame is None or frame.empty:
        return OBJECT_SPAN_DAYS
    agg = frame.groupby(frame["object_id"].astype(str))["mjd"].agg(["min", "max"])
    for object_id, row in agg.iterrows():
        OBJECT_SPAN_DAYS[str(object_id)] = max(float(row["max"] - row["min"]), 1.0)
    return OBJECT_SPAN_DAYS
