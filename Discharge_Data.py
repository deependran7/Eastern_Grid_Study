import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def calc_exceedance_q(flows, exceedance_pct=45):
    """
    Compute the discharge value at a given exceedance probability (e.g. Q45)
    from a flow-duration-curve perspective.

    Parameters
    ----------
    flows : array-like
        Discharge values (NaNs are dropped internally).
    exceedance_pct : float
        Exceedance probability in percent (default 45 -> Q45).

    Returns
    -------
    float
        Discharge value corresponding to the requested exceedance probability.
    """
    flows = pd.Series(flows).dropna().sort_values(ascending=False).values
    n = len(flows)
    if n == 0:
        return np.nan

    exceedance = np.arange(1, n + 1) / (n + 1) * 100
    return np.interp(exceedance_pct, exceedance, flows)


def Discharge_P_MAX_PU():
    # ---------- Read & prepare data ----------
    df = pd.read_csv("Data/Final-discharge-data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["Hour"] = df["Date"].dt.hour

    value_cols = df.columns.difference(["Date", "Month", "Day", "Hour"])

    # Average for each hour across all years
    avg_hourly = (
        df.groupby(["Month", "Day", "Hour"])[value_cols]
        .mean()
        .reset_index()
    )

    avg_hourly["Date"] = (
        pd.to_datetime(
            "2000-"
            + avg_hourly["Month"].astype(str).str.zfill(2)
            + "-"
            + avg_hourly["Day"].astype(str).str.zfill(2)
        )
        + pd.to_timedelta(avg_hourly["Hour"], unit="h")
    )

    cols = ["Date"] + [c for c in avg_hourly.columns if c not in ["Date", "Month", "Day", "Hour"]]
    avg_hourly = avg_hourly[cols].set_index("Date")
    df = avg_hourly.reset_index()

    date_col = "Date"
    plant_cols = [c for c in df.columns if c != date_col]

    # ---------- Q45 / intake discharge using the helper function ----------
    intake_df = pd.DataFrame({date_col: df[date_col]})
    q45_results = []

    for plant in plant_cols:
        q45 = calc_exceedance_q(df[plant], exceedance_pct=45)
        q45_results.append({"Plant": plant, "Q45 (m3/s)": q45})
        intake_df[plant] = np.minimum(df[plant], q45)

    q45_df = pd.DataFrame(q45_results)  # noqa: F841 (kept for potential export/debug)

    # ---------- Smoothing (7-day moving average on 15-min-ish data => 96 window) ----------
    smooth_df = intake_df.copy()
    for col in intake_df.columns:
        if col != date_col:
            smooth_df[col] = (
                intake_df[col].rolling(window=96, center=True, min_periods=1).mean()
            )

    # ---------- Normalize by max value per plant, clipped to <= 1 ----------
    max_norm_df = smooth_df.copy()
    for col in smooth_df.columns:
        if col != date_col:
            col_max = smooth_df[col].max()
            normalized = smooth_df[col] / col_max if col_max else smooth_df[col]
            max_norm_df[col] = normalized.clip(upper=1.0)  # enforce max <= 1

    max_norm_df = max_norm_df.set_index(date_col)

    # ---------- Expand to hourly resolution over one year ----------
    hourly_index = pd.date_range(start=max_norm_df.index.min(), periods=8760, freq="h")
    hourly_df = max_norm_df.reindex(hourly_index).interpolate(method="time")
    hourly_df.index = pd.date_range(start="2020-01-01", periods=8760, freq="h")

    # Re-clip after interpolation, since interpolation can overshoot slightly above 1
    hourly_df = hourly_df.clip(upper=0.99)
    max_norm_df = hourly_df

    # ---------- Aggregate stats across plants ----------
    data_cols = [c for c in max_norm_df.columns if c != date_col]
    mean_series = max_norm_df[data_cols].mean(axis=1)
    std_series = max_norm_df[data_cols].std(axis=1)

    upper = (mean_series + std_series).clip(upper=1.0)  # clamp upper band too
    lower = mean_series - std_series

    feature_df = pd.DataFrame({"mean": mean_series, "upper": upper, "lower": lower})
    feature_df.index.name = "Snapshot"

    # ---------- Plot ----------
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))

    avg_hourly.plot(legend=False, ax=ax[0], x_compat=True)
    hourly_df.plot(legend=False, ax=ax[1], x_compat=True)
    feature_df.plot(ax=ax[2], x_compat=True)
    ax[0].set_ylabel('Discharge ($m^3/sec$)')
    ax[1].set_ylabel('Normalized Discharge Exceedance')
    ax[2].set_ylabel('Normalized Statistics')

    for a in ax:
        a.xaxis.set_major_locator(mdates.MonthLocator())
        a.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        a.set_xlabel("")
        a.grid(False)
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.show()

    return feature_df

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_FILE = "Data/Hydro_Data/Final Data.xlsx"
YEAR = 2020
EXCLUDE = []  # names of non-RoR projects to leave out
SMOOTH_WINDOW = 24 * 30  # ~30-day rolling window (in hours) for a smooth visual curve
CI_METHOD = "95ci"  # "95ci" (mean +/- 1.96 * SE) or "percentile" (10th to 90th percentile)

MONTH_START = {  # approximate Gregorian start (month, day) of each Nepali month
    "Shrawan": (7, 17), "Bhadra": (8, 17), "Ashwin": (9, 17), "Kartik": (10, 18),
    "Mangsir": (11, 17), "Poush": (12, 16), "Magh": (1, 15), "Falgun": (2, 13),
    "Chaitra": (3, 14), "Baisakh": (4, 14), "Jestha": (5, 15), "Asadh": (6, 15),
}

JAN_TO_DEC_ORDER = [
    "Magh", "Falgun", "Chaitra", "Baisakh", "Jestha", "Asadh",
    "Shrawan", "Bhadra", "Ashwin", "Kartik", "Mangsir", "Poush",
]


def smooth_series(arr, window):
    if window <= 1:
        return arr.astype(float)
    half = window // 2
    n = len(arr)
    padded = pd.Series(
        np.concatenate([arr[-half:], arr, arr[:half]]),
        dtype=float,
    )
    return (
        padded.rolling(window=window, center=True, min_periods=1)
        .mean()
        .iloc[half : half + n]
        .to_numpy()
    )


def _format_month_only_xaxis(ax, year):
    """Show only Gregorian month names (Jan, Feb, ..., Dec) on the x-axis without year."""
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    t_start = mdates.date2num(pd.Timestamp(year, 1, 1))
    t_end = mdates.date2num(pd.Timestamp(year, 12, 31, 23))
    ax.set_xlim(t_start, t_end)
    ax.tick_params(axis="x", rotation=0)


def plot_hydro_profiles_and_boxplot(
    file_path,
    year=YEAR,
    exclude=EXCLUDE,
    smooth_window=SMOOTH_WINDOW,
    ci_method=CI_METHOD,
    save_figs=False,
):
    """
    Loads hydro data from `file_path`, plots separate figures for:
      1) Monthly generator box plots overlapped with average upper & lower bands (`year`),
      2) Two-panel smooth yearly curves for normalized generation and capacity factor (`year`),
    with month-only x-axis labels, and returns the 8760-hour `out` DataFrame.
    """
    df = pd.read_excel(file_path, sheet_name="Aggregated Data")
    df["Project"] = df["Project"].str.strip()
    df = df[~df["Project"].isin(exclude)]

    # ---------------- 1) Per-project normalized generation for box plot & bands ----------------
    proj_rows = []
    for (proj, fy), g in df.groupby(["Project", "FY"]):
        g = g.sort_values("Month Order")
        e = g["Generated Energy"]
        if e.isna().any() or len(g) != 12 or e.max() == e.min():
            continue
        norm = e / e.max()
        proj_rows.append(pd.DataFrame({
            "Project": proj,
            "FY": fy,
            "Month Order": g["Month Order"].to_numpy(),
            "Month": g["Month"].to_numpy(),
            "Norm": norm.to_numpy(),
        }))

    norm_df = pd.concat(proj_rows, ignore_index=True)
    proj_month_mean = (
        norm_df.groupby(["Project", "Month"], as_index=False)["Norm"]
        .mean()
    )

    # ---------------- 2) 8760-h calendar & month mapping ----------------
    t = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    t = t[~((t.month == 2) & (t.day == 29))]  # drop 29 Feb -> 8760 h
    n_hours = len(t)
    assert n_hours == 8760
    h = np.arange(n_hours)

    start_idx = {
        m_name: int(np.searchsorted(t, pd.Timestamp(year, *MONTH_START[m_name])))
        for m_name in JAN_TO_DEC_ORDER
    }
    starts = np.array([start_idx[m_name] for m_name in JAN_TO_DEC_ORDER])
    bounds = np.append(starts, starts[0] + n_hours)

    pos = np.searchsorted(starts, h, side="right") - 1
    month_of_hour = np.where(pos < 0, "Poush", np.array(JAN_TO_DEC_ORDER)[np.maximum(pos, 0)])

    projects = sorted(proj_month_mean["Project"].unique())
    hourly_by_proj = {}
    for proj in projects:
        m_map = (
            proj_month_mean[proj_month_mean["Project"] == proj]
            .set_index("Month")["Norm"]
            .to_dict()
        )
        hourly_vals = np.array([m_map.get(m_name, np.nan) for m_name in month_of_hour], dtype=float)
        hourly_by_proj[proj] = smooth_series(np.clip(hourly_vals, 0, 1), smooth_window)

    mat = np.vstack([hourly_by_proj[p] for p in projects])
    mean_curve = np.nanmean(mat, axis=0)
    n_valid = np.sum(~np.isnan(mat), axis=0)

    if ci_method == "percentile":
        lower_band = np.nanpercentile(mat, 10, axis=0)
        upper_band = np.nanpercentile(mat, 90, axis=0)
        band_label = "10th-90th percentile band"
    else:
        std_curve = np.nanstd(mat, axis=0, ddof=1)
        se_curve = std_curve / np.sqrt(np.maximum(n_valid, 1))
        ci_half = 1.96 * se_curve
        lower_band = np.clip(mean_curve - ci_half, 0, 1)
        upper_band = np.clip(mean_curve + ci_half, 0, 1)
        band_label = "95% CI (mean ± 1.96 SE)"

    # ---------------- 3) Separate Figure 1: Monthly box plot + average upper & lower bands ----------------
    change_idx = np.flatnonzero(month_of_hour[1:] != month_of_hour[:-1]) + 1
    segments = np.split(np.arange(n_hours), change_idx)

    box_data = []
    box_positions = []
    avg_upper_per_seg = []
    avg_lower_per_seg = []
    t_num = mdates.date2num(t)

    for seg in segments:
        box_positions.append(float(np.mean(t_num[seg])))

        proj_vals_seg = np.nanmean(mat[:, seg], axis=1)
        proj_vals_seg = proj_vals_seg[~np.isnan(proj_vals_seg)]
        box_data.append(proj_vals_seg)

        avg_upper_per_seg.append(float(np.nanmean(upper_band[seg])))
        avg_lower_per_seg.append(float(np.nanmean(lower_band[seg])))

    box_positions = np.array(box_positions)
    avg_upper_per_seg = np.array(avg_upper_per_seg)
    avg_lower_per_seg = np.array(avg_lower_per_seg)

    fig_box, ax_box = plt.subplots(figsize=(14, 6.5))
    ax_box.fill_between(
        t_num,
        lower_band,
        upper_band,
        color="tab:orange",
        alpha=0.18,
        label=band_label,
        zorder=1,
    )
    ax_box.plot(
        box_positions,
        avg_upper_per_seg,
        color="darkorange",
        marker="^",
        linestyle="--",
        lw=1.8,
        label="Segment avg upper band",
        zorder=4,
    )
    ax_box.plot(
        box_positions,
        avg_lower_per_seg,
        color="saddlebrown",
        marker="v",
        linestyle="--",
        lw=1.8,
        label="Segment avg lower band",
        zorder=4,
    )
    ax_box.plot(
        t_num,
        mean_curve,
        color="tab:red",
        lw=2.0,
        label=f"Ensemble mean ({len(projects)} generators)",
        zorder=3,
    )

    bp = ax_box.boxplot(
        box_data,
        positions=box_positions,
        widths=10.0,
        patch_artist=True,
        showfliers=True,
        zorder=2,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("steelblue")
        patch.set_alpha(0.45)
        patch.set_edgecolor("navy")
        patch.set_linewidth(1.2)
    for median in bp["medians"]:
        median.set_color("navy")
        median.set_linewidth(1.8)

    _format_month_only_xaxis(ax_box, year)
    ax_box.set_ylim(0, 1.05)
    ax_box.set_ylabel("Normalized generation (0 - 1)")
    #ax_box.set_title(
    #    f"Monthly Generator Box Plots with Average Upper & Lower Bands ({year}, {smooth_window // 24}-day smooth)",
    #    fontweight="bold",
    #)
    ax_box.grid(alpha=0.3)
    ax_box.legend(loc="upper right")
    fig_box.tight_layout()
    if save_figs:
        fig_box.savefig(f"Images/Supp_monthly_boxplot_bands_{year}.png", dpi=200)

    # ---------------- 4) Monthly tables & `out` DataFrame ----------------
    names = df.drop_duplicates("Month Order").set_index("Month Order")["Month"].sort_index()
    fy_norm = norm_df.groupby(["Month Order", "FY"])["Norm"].mean().unstack()

    m = (
        df.groupby(["FY", "Month Order"], as_index=False)
          .agg(kw=("Capacity (KW)", "sum"), inst=("Installed Capacity (KW)", "sum"))
    )
    m["CF"] = m["kw"] / m["inst"]
    fy_cf = m.pivot(index="Month Order", columns="FY", values="CF")

    monthly = pd.DataFrame({
        "Month": names,
        "Max": fy_norm.max(axis=1), "Mean": fy_norm.mean(axis=1), "Min": fy_norm.min(axis=1),
        "Max_CF": fy_cf.max(axis=1), "Mean_CF": fy_cf.mean(axis=1), "Min_CF": fy_cf.min(axis=1),
    }).set_index("Month")

    out = pd.DataFrame({
        "Hour_of_Year": h + 1,
        "datetime": t,
        "Nepali_Month": month_of_hour,
    })

    month_to_vals = {col: monthly[col].to_dict() for col in monthly.columns}
    for col in monthly.columns:
        vals = np.array([month_to_vals[col][m_name] for m_name in month_of_hour], dtype=float)
        out[col] = np.clip(vals, 0, 1).round(5)

    assert (out["Max"] >= out["Mean"]).all() and (out["Mean"] >= out["Min"]).all()
    assert (out["Max_CF"] >= out["Mean_CF"]).all() and (out["Mean_CF"] >= out["Min_CF"]).all()
    print(f"rows: {len(out)} | interpolation: none (direct monthly assignment)")

    # ---------------- 5) Separate Figure 2: Smooth yearly curves (Norm & CF) ----------------
    fig_prof, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True)

    for ax, cols, ttl in [
        (a1, ["Max", "Mean", "Min"], "Normalized generation (0 - 1)"),
        (a2, ["Max_CF", "Mean_CF", "Min_CF"], "Capacity factor (fraction)"),
    ]:
        for c, col in zip(cols, ["tab:red", "tab:blue", "tab:green"]):
            smooth_curve = smooth_series(out[c].to_numpy(), smooth_window)
            ax.plot(out["datetime"], smooth_curve, color=col, lw=2.0, label=c.replace("_CF", ""))

            pts = [monthly.loc[n, c] for n in JAN_TO_DEC_ORDER]
            mid_idx = [min(int((bounds[i] + bounds[i + 1]) // 2), n_hours - 1) for i in range(12)]
            ax.scatter(
                out["datetime"].iloc[mid_idx],
                pts,
                color=col,
                s=22,
                zorder=3,
                edgecolor="k",
                linewidth=0.4,
            )

        ax.set_ylabel(ttl)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")

    _format_month_only_xaxis(a2, year)
    #a1.set_title(
    #    f"Hourly profile {year} (8760 h) - direct monthly values with smooth yearly curve "
    #    f"({smooth_window // 24}-day rolling average; dots = monthly table values)",
    #    fontweight="bold",
    #)
    fig_prof.tight_layout()
    if save_figs:
        fig_prof.savefig(f"Images/Supp_hourly_profile_smooth.png", dpi=200)

    plt.show()
    return out


