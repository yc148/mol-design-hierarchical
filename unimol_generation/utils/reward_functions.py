from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

import numpy as np
from scipy.integrate import trapezoid


_HC_EV_NM = 1239.84193
_WINDOW_MIN_WL_NM = 400.0
_WINDOW_MAX_WL_NM = 700.0
_WINDOW_MIN_EV = _HC_EV_NM / _WINDOW_MAX_WL_NM
_WINDOW_MAX_EV = _HC_EV_NM / _WINDOW_MIN_WL_NM
_JACOBIAN_REF_WL_NM = 500.0


@dataclass(frozen=True)
class AbsorptionRewardConfig:
    mode: str = "absorption_weighted"
    temp: float = 0.1
    peak_target: Optional[float] = None
    target_intensity: Optional[float] = 2.2e5
    centroid_window: float = 0.5
    peak_kernel: str = "gaussian"
    peak_sigma: float = 0.2
    weights: tuple[float, float] = (0.35, 0.65)
    spectrum_min: float = 1.5
    spectrum_max: float = 10.0


RewardConfig = AbsorptionRewardConfig
DEFAULT_FIRST_PEAK_FWHM_TARGET = 0.1


@dataclass(frozen=True)
class EmissionRewardConfig(AbsorptionRewardConfig):
    mode: str = "red_emission"
    temp: float = 0.1
    spectrum_min: float = 1.5498
    spectrum_max: float = 3.5428
    color_coordinates: tuple[float, float] = (0.559, 0.518)


@dataclass(frozen=True)
class RedEmissionRewardConfig(EmissionRewardConfig):
    mode: str = "red_emission"
    color_coordinates: tuple[float, float] = (0.559, 0.518)


@dataclass(frozen=True)
class GreenEmissionRewardConfig(EmissionRewardConfig):
    mode: str = "green_emission"
    color_coordinates: tuple[float, float] = (0.066, 0.574)


@dataclass(frozen=True)
class BlueEmissionRewardConfig(EmissionRewardConfig):
    mode: str = "blue_emission"
    color_coordinates: tuple[float, float] = (0.147, 0.115)


@dataclass(frozen=True)
class FirstPeakFwhmRewardConfig(AbsorptionRewardConfig):
    mode: str = "first_peak_fwhm"
    fwhm_target: float = DEFAULT_FIRST_PEAK_FWHM_TARGET

_REWARD_REGISTRY: Dict[str, Callable] = {}
_EMISSION_CONFIG_REGISTRY = {
    "red_emission": RedEmissionRewardConfig,
    "green_emission": GreenEmissionRewardConfig,
    "blue_emission": BlueEmissionRewardConfig,
}
_ABSORPTION_MODE_ALIASES = {
    "absorption_intensity",
    "absorption_peak",
    "absorption_weighted",
}
_PROPERTY_ONLY_MODE_ALIASES = {
    "first_peak_fwhm",
}


def register_reward(name: str):
    def decorator(fn: Callable):
        _REWARD_REGISTRY[name] = fn
        return fn

    return decorator


def get_available_reward_modes() -> tuple[str, ...]:
    return tuple(sorted(_REWARD_REGISTRY.keys()))


def parse_reward_weights(weights: str | Sequence[float]) -> tuple[float, float]:
    if isinstance(weights, str):
        parts = [float(x) for x in weights.split(",") if x.strip()]
    else:
        parts = [float(x) for x in weights]

    if not parts:
        return (1.0, 1.0)
    if len(parts) == 1:
        return (parts[0], 0.0)
    return (parts[0], parts[1])


def _sanitize_spectrum(pred_spectrum) -> Optional[np.ndarray]:
    if pred_spectrum is None:
        return None
    spectrum = np.asarray(pred_spectrum, dtype=np.float32)
    if spectrum.size == 0:
        return None
    return np.clip(spectrum, a_min=0.0, a_max=None)


def _get_spectrum_x(length: int, config: RewardConfig) -> np.ndarray:
    if length <= 1:
        return np.array([config.spectrum_min], dtype=np.float32)
    return np.linspace(config.spectrum_min, config.spectrum_max, num=length, dtype=np.float32)


def build_reward_config(
    mode: str,
    temp: float = 0.1,
    peak_target: Optional[float] = None,
    fwhm_target: Optional[float] = DEFAULT_FIRST_PEAK_FWHM_TARGET,
    target_intensity: Optional[float] = 2.2e5,
    centroid_window: float = 0.5,
    peak_kernel: str = "gaussian",
    peak_sigma: float = 0.2,
    weights: Sequence[float] = (1.0, 1.0),
    spectrum_min: Optional[float] = None,
    spectrum_max: Optional[float] = None,
):
    config_cls = _EMISSION_CONFIG_REGISTRY.get(mode)
    if config_cls is not None:
        kwargs = {
            "temp": float(temp),
        }
        if spectrum_min is not None:
            kwargs["spectrum_min"] = float(spectrum_min)
        if spectrum_max is not None:
            kwargs["spectrum_max"] = float(spectrum_max)
        return config_cls(**kwargs)

    if mode in _PROPERTY_ONLY_MODE_ALIASES:
        resolved_fwhm_target = (
            DEFAULT_FIRST_PEAK_FWHM_TARGET if fwhm_target is None else float(fwhm_target)
        )
        return FirstPeakFwhmRewardConfig(
            mode=mode,
            temp=float(temp),
            fwhm_target=resolved_fwhm_target,
            spectrum_min=1.5 if spectrum_min is None else float(spectrum_min),
            spectrum_max=10.0 if spectrum_max is None else float(spectrum_max),
        )

    if mode not in _ABSORPTION_MODE_ALIASES:
        raise ValueError(
            f"Unknown reward mode: {mode}. Available modes: {', '.join(get_available_reward_modes())}"
        )

    return AbsorptionRewardConfig(
        mode=mode,
        temp=float(temp),
        peak_target=peak_target,
        target_intensity=target_intensity,
        centroid_window=float(centroid_window),
        peak_kernel=peak_kernel,
        peak_sigma=float(peak_sigma),
        weights=parse_reward_weights(weights),
        spectrum_min=1.5 if spectrum_min is None else float(spectrum_min),
        spectrum_max=10.0 if spectrum_max is None else float(spectrum_max),
    )


def _coerce_reward_config(config: Optional[RewardConfig]):
    if config is None:
        return AbsorptionRewardConfig()

    mode = getattr(config, "mode", AbsorptionRewardConfig.mode)
    if mode in _EMISSION_CONFIG_REGISTRY:
        if isinstance(config, EmissionRewardConfig):
            return config
        return build_reward_config(
            mode=mode,
            temp=getattr(config, "temp", 0.1),
            spectrum_min=getattr(config, "spectrum_min", None),
            spectrum_max=getattr(config, "spectrum_max", None),
        )

    if isinstance(config, AbsorptionRewardConfig):
        return config

    if mode in _PROPERTY_ONLY_MODE_ALIASES:
        return build_reward_config(
            mode=mode,
            temp=getattr(config, "temp", 0.1),
            fwhm_target=getattr(config, "fwhm_target", DEFAULT_FIRST_PEAK_FWHM_TARGET),
            spectrum_min=getattr(config, "spectrum_min", None),
            spectrum_max=getattr(config, "spectrum_max", None),
        )

    return build_reward_config(
        mode=mode,
        temp=getattr(config, "temp", 0.1),
        peak_target=getattr(config, "peak_target", None),
        target_intensity=getattr(config, "target_intensity", None),
        centroid_window=getattr(config, "centroid_window", 0.5),
        peak_kernel=getattr(config, "peak_kernel", "gaussian"),
        peak_sigma=getattr(config, "peak_sigma", 0.2),
        weights=getattr(config, "weights", (1.0, 1.0)),
        spectrum_min=getattr(config, "spectrum_min", None),
        spectrum_max=getattr(config, "spectrum_max", None),
    )

def energy_to_wavelength(energy_ev):
    energy = np.asarray(energy_ev, dtype=np.float64)
    return _HC_EV_NM / np.clip(energy, a_min=1e-12, a_max=None)


def _window_spectrum_400_700nm(spectrum: np.ndarray, config: RewardConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (x_eV, y) restricted to 400-700 nm equivalent energy window."""
    y = _sanitize_spectrum(spectrum)
    if y is None:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    x_ev = _get_spectrum_x(len(y), config)
    mask = (x_ev >= _WINDOW_MIN_EV) & (x_ev <= _WINDOW_MAX_EV)
    if not np.any(mask):
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    return x_ev[mask].astype(np.float32), y[mask].astype(np.float32)


def _full_spectrum_ev(spectrum: np.ndarray, config: RewardConfig) -> tuple[np.ndarray, np.ndarray]:
    y = _sanitize_spectrum(spectrum)
    if y is None:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    x_ev = _get_spectrum_x(len(y), config)
    return x_ev.astype(np.float32), y.astype(np.float32)

def _resolve_target_peak(target_spectrum, config: RewardConfig) -> Optional[float]:
    if config.peak_target is not None:
        return float(config.peak_target)
    if target_spectrum is None:
        return None

    target = np.asarray(target_spectrum, dtype=np.float32)
    if target.size == 0:
        return None
    x = _get_spectrum_x(len(target), config)
    return float(x[int(np.argmax(target))])


def _resolve_target_intensity(target_spectrum, config: RewardConfig) -> Optional[float]:
    if config.target_intensity is not None:
        return float(config.target_intensity)
    target = _sanitize_spectrum(target_spectrum)
    if target is None:
        return None
    return float(np.max(target))


def _target_intensity_score(spectrum: np.ndarray, target_intensity: Optional[float], temp: float) -> float:
    if target_intensity is None:
        return 0.0

    pred_intensity = float(np.max(spectrum)) if spectrum.size > 0 else 0.0
    safe_temp = max(float(temp), 1e-6)
    return float(np.exp(-abs(pred_intensity - float(target_intensity)) / safe_temp))


def _resample_to_length(values: np.ndarray, config: RewardConfig, length: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == length:
        return values
    src_x = _get_spectrum_x(len(values), config)
    dst_x = _get_spectrum_x(length, config)
    return np.interp(dst_x, src_x, values).astype(np.float32)


def _build_target_peak_template(
    target_spectrum,
    target_peak: Optional[float],
    config: RewardConfig,
    length: int,
) -> Optional[np.ndarray]:
    target = _sanitize_spectrum(target_spectrum)
    if target is not None:
        return _resample_to_length(target, config, length)
    if target_peak is None:
        return None

    x = _get_spectrum_x(length, config)
    sigma = max(float(config.peak_sigma), 1e-6)
    dx = (x - float(target_peak)) / sigma
    if config.peak_kernel == "lorentzian":
        template = 1.0 / (1.0 + dx * dx)
    else:
        template = np.exp(-0.5 * dx * dx)
    return template.astype(np.float32)


def _peak_shape_inner_product(
    spectrum: np.ndarray,
    target_spectrum,
    target_peak: Optional[float],
    config: RewardConfig,
) -> float:
    template = _build_target_peak_template(target_spectrum, target_peak, config, len(spectrum))
    if template is None:
        return 0.0

    x = _get_spectrum_x(len(spectrum), config)
    peak_center = float(target_peak) if target_peak is not None else float(x[int(np.argmax(template))])
    if config.centroid_window > 0:
        mask = np.abs(x - peak_center) <= float(config.centroid_window)
        if mask.any():
            spectrum = spectrum[mask]
            template = template[mask]

    spectrum = np.asarray(spectrum, dtype=np.float32)
    template = np.asarray(template, dtype=np.float32)
    spectrum_norm = np.linalg.norm(spectrum)
    template_norm = np.linalg.norm(template)
    if spectrum_norm <= 1e-12 or template_norm <= 1e-12:
        return 0.0
    return float(np.dot(spectrum / spectrum_norm, template / template_norm))

#reward functions for color matching, based on CIE 1931 color matching functions
def cie1931_xbar(l):
    return (0.362*np.exp(-0.5*((l-442.0)/16.0)**2)
             +1.056*np.exp(-0.5*((l-599.8)/37.9)**2)
             -0.065*np.exp(-0.5*((l-501.1)/20.4)**2))
def cie1931_ybar(l):
    return (0.821*np.exp(-0.5*((l-568.8)/46.9)**2)
             +0.286*np.exp(-0.5*((l-530.9)/16.3)**2))
def cie1931_zbar(l):
    return (1.217*np.exp(-0.5*((l-437.0)/11.8)**2)
             +0.681*np.exp(-0.5*((l-459.0)/26.0)**2))

def spectrum_to_xyz(spectrum, config: EmissionRewardConfig):
    x_ev, y = _window_spectrum_400_700nm(spectrum, config)
    if x_ev.size == 0:
        return 0.0, 0.0, 0.0

    wavelength_nm = energy_to_wavelength(x_ev).astype(np.float32)
    # Variable substitution in eV domain with stabilized Jacobian term: 1 / (lambda / 500)^2.
    jacobian = 1.0 / (np.square(wavelength_nm / _JACOBIAN_REF_WL_NM) + 1e-12)

    integrand_x = y * cie1931_xbar(wavelength_nm) * jacobian
    integrand_y = y * cie1931_ybar(wavelength_nm) * jacobian
    integrand_z = y * cie1931_zbar(wavelength_nm) * jacobian

    X = float(trapezoid(integrand_x, x_ev))
    Y = float(trapezoid(integrand_y, x_ev))
    Z = float(trapezoid(integrand_z, x_ev))
    return X, Y, Z

def color_coordinates_cie1976(X, Y, Z):
    # Convert XYZ to xy chromaticity coordinates
    sum_xyz = X + 15.0 * Y + 3.0 * Z
    if sum_xyz > 1e-12:
        x = 4.0 * X / sum_xyz
        y = 9.0 * Y / sum_xyz
    else:
        x = 0.0
        y = 0.0
    return x, y

def color_distance_score(coord1, coord2, temp):
    safe_temp = max(float(temp), 1e-6)
    distance = np.sqrt((coord1[0] - coord2[0]) ** 2 + (coord1[1] - coord2[1]) ** 2)
    return float(np.exp(-distance / safe_temp))


def _interp_x_at_y_half(x1: float, y1: float, x2: float, y2: float, y_half: float) -> float:
    dy = float(y2) - float(y1)
    if abs(dy) <= 1e-12:
        return float(x1)
    t = (float(y_half) - float(y1)) / dy
    return float(x1 + t * (float(x2) - float(x1)))


def _main_peak_hwhm_ev_from_spectrum(spectrum: np.ndarray, config: RewardConfig) -> Optional[float]:
    """
    Compute main-peak HWHM in eV with a full-spectrum peak search.

    The peak is selected on the full spectrum first. The 400-700 nm equivalent
    window is only used as a validity gate for the half-height crossing points:
    if either crossing falls outside the window, return a large sentinel value.
    This avoids replacing the true global peak with a lower in-window peak.
    """
    x_ev, y = _full_spectrum_ev(spectrum, config)
    if y.size < 3:
        return None

    peak_idx = int(np.argmax(y))
    peak_val = float(y[peak_idx])
    if peak_val <= 0.0:
        return None
    y_half = 0.5 * peak_val

    left_cross_ev = None
    for j in range(peak_idx - 1, -1, -1):
        if float(y[j]) < y_half:
            left_cross_ev = _interp_x_at_y_half(
                float(x_ev[j]), float(y[j]),
                float(x_ev[j + 1]), float(y[j + 1]),
                y_half,
            )
            break

    right_cross_ev = None
    for j in range(peak_idx + 1, len(y)):
        if float(y[j]) < y_half:
            right_cross_ev = _interp_x_at_y_half(
                float(x_ev[j - 1]), float(y[j - 1]),
                float(x_ev[j]), float(y[j]),
                y_half,
            )
            break

    if left_cross_ev is None or right_cross_ev is None:
        return 1.0

    if not (_WINDOW_MIN_EV <= left_cross_ev <= _WINDOW_MAX_EV):
        return 1.0
    if not (_WINDOW_MIN_EV <= right_cross_ev <= _WINDOW_MAX_EV):
        return 1.0

    return float(abs(right_cross_ev - left_cross_ev) * 0.5)


def _main_peak_hwhm_nm_from_spectrum(spectrum: np.ndarray, config: RewardConfig) -> Optional[float]:
    # Backward-compatible wrapper; returns eV value under the new design.
    return _main_peak_hwhm_ev_from_spectrum(spectrum, config)


def compute_main_peak_hwhm_nm(
    spectrum,
    spectrum_min: float = 1.5,
    spectrum_max: float = 10.0,
) -> Optional[float]:
    # Backward-compatible API name; returns eV value under the new design.
    cfg = AbsorptionRewardConfig(spectrum_min=float(spectrum_min), spectrum_max=float(spectrum_max))
    return _main_peak_hwhm_ev_from_spectrum(spectrum, cfg)


def compute_main_peak_hwhm_ev(
    spectrum,
    spectrum_min: float = 1.5,
    spectrum_max: float = 10.0,
) -> Optional[float]:
    cfg = AbsorptionRewardConfig(spectrum_min=float(spectrum_min), spectrum_max=float(spectrum_max))
    return _main_peak_hwhm_ev_from_spectrum(spectrum, cfg)


def compute_first_peak_hwhm_reward_from_value(
    hwhm_ev: Optional[float],
    target_hwhm_ev: float,
    temp: float,
) -> float:
    """
    Reward semantics for first_peak_fwhm mode.
    NOTE: despite legacy arg name `fwhm_target`, the compared quantity is now HWHM in eV.
    """
    if hwhm_ev is None:
        return 0.0
    d0 = float(target_hwhm_ev)
    if d0 <= 0.0:
        return 0.0
    safe_temp = max(float(temp), 1e-6)
    safe_d0 = max(float(d0), 1e-8)
    return float(np.exp(-abs(float(hwhm_ev) - safe_d0) / (safe_temp * safe_d0)))

@register_reward("absorption_intensity")
def reward_absorption_intensity(
    spectrum: np.ndarray,
    target_spectrum=None,
    predicted_properties=None,
    config: Optional[RewardConfig] = None,
) -> float:
    cfg = _coerce_reward_config(config)
    target_intensity = _resolve_target_intensity(target_spectrum, cfg)
    return float(cfg.weights[0] * _target_intensity_score(spectrum, target_intensity, cfg.temp))


@register_reward("absorption_peak")
def reward_absorption_peak(
    spectrum: np.ndarray,
    target_spectrum=None,
    predicted_properties=None,
    config: Optional[RewardConfig] = None,
) -> float:
    cfg = _coerce_reward_config(config)
    target_peak = _resolve_target_peak(target_spectrum, cfg)
    return float(cfg.weights[1] * _peak_shape_inner_product(spectrum, target_spectrum, target_peak, cfg))


@register_reward("absorption_weighted")
def reward_absorption_weighted(
    spectrum: np.ndarray,
    target_spectrum=None,
    predicted_properties=None,
    config: Optional[RewardConfig] = None,
) -> float:
    cfg = _coerce_reward_config(config)
    target_peak = _resolve_target_peak(target_spectrum, cfg)
    target_intensity = _resolve_target_intensity(target_spectrum, cfg)
    intensity_score = _target_intensity_score(spectrum, target_intensity, cfg.temp)
    peak_score = _peak_shape_inner_product(spectrum, target_spectrum, target_peak, cfg)
    return float(cfg.weights[0] * intensity_score + cfg.weights[1] * peak_score)

@register_reward("red_emission")
def reward_red_emission(
    spectrum: np.ndarray,
    target_spectrum=None,
    predicted_properties=None,
    config: Optional[EmissionRewardConfig] = None,
) -> float:
    cfg = _coerce_reward_config(config)
    X, Y, Z = spectrum_to_xyz(spectrum, cfg)
    x, y = color_coordinates_cie1976(X, Y, Z)
    return float(color_distance_score((x, y), cfg.color_coordinates, cfg.temp))
@register_reward("green_emission")
def reward_green_emission(
    spectrum: np.ndarray,
    target_spectrum=None,
    predicted_properties=None,
    config: Optional[EmissionRewardConfig] = None,
) -> float:
    cfg = _coerce_reward_config(config)
    X, Y, Z = spectrum_to_xyz(spectrum, cfg)
    x, y = color_coordinates_cie1976(X, Y, Z)
    return float(color_distance_score((x, y), cfg.color_coordinates, cfg.temp))
@register_reward("blue_emission")
def reward_blue_emission(
    spectrum: np.ndarray,
    target_spectrum=None,
    predicted_properties=None,
    config: Optional[EmissionRewardConfig] = None,
) -> float:
    cfg = _coerce_reward_config(config)
    X, Y, Z = spectrum_to_xyz(spectrum, cfg)
    x, y = color_coordinates_cie1976(X, Y, Z)
    return float(color_distance_score((x, y), cfg.color_coordinates, cfg.temp))


@register_reward("first_peak_fwhm")
def reward_first_peak_fwhm(
    spectrum: np.ndarray,
    target_spectrum=None,
    predicted_properties=None,
    config: Optional[FirstPeakFwhmRewardConfig] = None,
) -> float:
    cfg = _coerce_reward_config(config)
    if not isinstance(cfg, FirstPeakFwhmRewardConfig):
        cfg = build_reward_config(
            mode="first_peak_fwhm",
            temp=getattr(cfg, "temp", 0.1),
            fwhm_target=getattr(cfg, "fwhm_target", None),
            spectrum_min=getattr(cfg, "spectrum_min", None),
            spectrum_max=getattr(cfg, "spectrum_max", None),
        )

    d = _main_peak_hwhm_ev_from_spectrum(spectrum, cfg)
    d0 = float(getattr(cfg, "fwhm_target", DEFAULT_FIRST_PEAK_FWHM_TARGET))
    return compute_first_peak_hwhm_reward_from_value(d, d0, float(cfg.temp))

def compute_reward(
    pred_spectrum,
    target_spectrum=None,
    predicted_properties=None,
    config: Optional[RewardConfig] = None,
) -> float:
    cfg = _coerce_reward_config(config)
    reward_fn = _REWARD_REGISTRY.get(cfg.mode)
    if reward_fn is None:
        raise ValueError(
            f"Unknown reward mode: {cfg.mode}. Available modes: {', '.join(get_available_reward_modes())}"
        )

    spectrum = _sanitize_spectrum(pred_spectrum)
    if spectrum is None:
        return 0.0

    return float(
        reward_fn(
            spectrum=spectrum,
            target_spectrum=target_spectrum,
            predicted_properties=predicted_properties,
            config=cfg,
        )
    )
