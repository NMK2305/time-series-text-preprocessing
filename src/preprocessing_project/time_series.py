"""Time-series methods shared by experiment cells."""

import warnings
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.stattools import adfuller, grangercausalitytests, kpss


def interpolate_cubic(series):
    observed = series.notna().to_numpy()
    observed_hours = np.flatnonzero(observed)
    curve = CubicSpline(
        observed_hours, series.loc[observed].to_numpy(), bc_type="natural", extrapolate=False
    )
    result = series.copy()
    result.loc[~observed] = curve(np.flatnonzero(~observed))
    return result


def benchmark_imputation(series, rng, mask_fraction=0.05):
    observed = np.flatnonzero(series.notna())
    masked_positions = np.sort(rng.choice(observed, round(mask_fraction * len(observed)), replace=False))
    masked = series.copy()
    masked.iloc[masked_positions] = np.nan
    candidates = {
        "Forward fill": masked.ffill(),
        "Linear": masked.interpolate(method="linear", limit_area="inside"),
        "Polynomial degree 2": masked.interpolate(method="polynomial", order=2),
        "Polynomial degree 3": masked.interpolate(method="polynomial", order=3),
        "Cubic spline": interpolate_cubic(masked),
    }

    comparison = pd.DataFrame({method: values.iloc[masked_positions] for method, values in candidates.items()})
    scoreable = comparison.dropna().index
    truth = series.loc[scoreable]
    residuals = comparison.loc[scoreable].subtract(truth, axis="index")
    results = []
    for method in candidates:
        ljung_box = acorr_ljungbox(residuals[method], lags=[10, 24], return_df=True)
        results.append({
            "Method": method, "Available estimates": int(comparison[method].notna().sum()),
            "MAE": mean_absolute_error(truth, comparison.loc[scoreable, method]),
            "RMSE": root_mean_squared_error(truth, comparison.loc[scoreable, method]),
            "Ljung–Box Q(10)": ljung_box.loc[10, "lb_stat"],
            "Ljung–Box p(10)": ljung_box.loc[10, "lb_pvalue"],
            "Ljung–Box Q(24)": ljung_box.loc[24, "lb_stat"],
            "Ljung–Box p(24)": ljung_box.loc[24, "lb_pvalue"],
        })
    return pd.DataFrame(results).set_index("Method").sort_values("RMSE"), residuals, masked_positions


def phillips_perron(values, bandwidth=None):
    """Intercept-only PP Z-tau with a Bartlett long-run variance estimate."""
    values = np.asarray(values, dtype=float)
    lagged = values[:-1]
    n = len(lagged)
    if bandwidth is None:
        bandwidth = min(n - 1, int(np.ceil(12 * (n / 100) ** 0.25)))
    design = np.column_stack((np.ones(n), lagged))
    regression = OLS(values[1:], design).fit()
    residuals = regression.resid
    gamma_zero = np.dot(residuals, residuals) / n
    long_run_variance = gamma_zero
    for lag in range(1, bandwidth + 1):
        covariance = np.dot(residuals[lag:], residuals[:-lag]) / n
        long_run_variance += 2 * (1 - lag / (bandwidth + 1)) * covariance
    if long_run_variance <= 0 or gamma_zero <= 0:
        raise ValueError("Phillips–Perron requires a positive residual variance.")

    rho = regression.params[1]
    sigma = regression.bse[1]
    residual_std = np.sqrt(regression.mse_resid)
    variance_correction = (long_run_variance - gamma_zero) / np.sqrt(long_run_variance)
    tau = np.sqrt(gamma_zero / long_run_variance) * (rho - 1) / sigma
    tau -= 0.5 * variance_correction * n * sigma / residual_std
    return tau, mackinnonp(tau, regression="c", N=1), bandwidth


def stationarity_summary(series_by_method):
    results = []
    for method, series in series_by_method.items():
        values = series.dropna().to_numpy()
        adf_stat, adf_p, adf_lags, *_ = adfuller(values, maxlag=24, regression="c", autolag="AIC")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=InterpolationWarning)
            kpss_stat, kpss_p, kpss_lags, _ = kpss(values, regression="c", nlags="auto")
        pp_stat, pp_p, bandwidth = phillips_perron(values)
        both_reject_unit_root = adf_p < 0.05 and pp_p < 0.05
        conclusion = "Consistent with level stationarity" if both_reject_unit_root and kpss_p >= 0.05 else "Mixed or nonstationary"
        kpss_bound = {0.01: "≤ lower bound", 0.10: "≥ upper bound"}.get(kpss_p, "interior")
        results.append({
            "Series": method, "n": len(values), "ADF stat": adf_stat, "ADF p": adf_p, "ADF lags": adf_lags,
            "KPSS stat": kpss_stat, "KPSS p": kpss_p, "KPSS lags": kpss_lags, "KPSS table": kpss_bound,
            "PP stat": pp_stat, "PP p": pp_p, "PP bandwidth": bandwidth, "Conclusion": conclusion,
        })
    return pd.DataFrame(results).set_index("Series")


def rolling_features(series, windows):
    columns = {}
    for window in windows:
        stats = series.rolling(window, min_periods=window)
        for statistic in ("mean", "std", "min", "max", "skew"):
            values = getattr(stats, statistic)()
            columns[f"roll_{window}h_{statistic}"] = values
    return pd.DataFrame(columns, index=series.index)


def granger_matrix(changes, lag):
    """Rows are candidate predictors, columns are candidate responses."""
    p_values = pd.DataFrame(np.nan, index=changes.columns, columns=changes.columns)
    results = []
    for cause, effect in permutations(changes.columns, 2):
        with redirect_stdout(StringIO()):
            fit = grangercausalitytests(changes[[effect, cause]], maxlag=[lag])
        statistic, p_value, df_denom, df_num = fit[lag][0]["ssr_ftest"]
        results.append({
            "Predictor": cause, "Response": effect, "F": statistic, "p": p_value,
            "df numerator": df_num, "df denominator": df_denom,
        })
    tests = pd.DataFrame(results)
    rejects, adjusted, _, _ = multipletests(tests["p"], alpha=0.05, method="fdr_bh")
    tests["BH q"] = adjusted
    tests["q < 0.05"] = rejects
    for _, result in tests.iterrows():
        p_values.loc[result["Predictor"], result["Response"]] = result["BH q"]
    return p_values, tests.sort_values("BH q")
