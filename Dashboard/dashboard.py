import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Page config
st.set_page_config(
    page_title="Beijing Air Quality Dashboard (2013–2017)",
    page_icon="🌫️",
    layout="wide",
)

sns.set_theme(style="whitegrid")


@st.cache_data
def load_data():
    """Load cleaned air quality data from local CSV or compressed CSV.GZ."""
    possible_paths = [
        "dashboard/main_data.csv",
        "dashboard/main_data.csv.gz",
        "main_data.csv",
        "main_data.csv.gz",
    ]
    data_path = next((p for p in possible_paths if os.path.exists(p)), None)
    if data_path is None:
        st.error(
            "Dataset not found! Please save your cleaned dataframe as "
            "`dashboard/main_data.csv` (or `.csv.gz`) before running the dashboard."
        )
        st.stop()

    df = pd.read_csv(data_path)
    df["datetime"] = pd.to_datetime(df["datetime"])

    # Ensure season column exists (Winter: Dec–Feb, Non-Winter: Mar–Nov)
    if "season" not in df.columns:
        df["season"] = np.where(
            df["month"].isin([12, 1, 2]), "Winter (Dec–Feb)", "Non-Winter (Mar–Nov)"
        )

    # PM2.5 spike flag (> 75 µg/m³)
    if "pm25_spike" not in df.columns:
        df["pm25_spike"] = (df["PM2.5"] > 75).astype(int)

    return df


def compute_correlation_with_spikes(df_subset, features):
    """Compute Pearson correlation of weather & pollutant features against PM2.5 spike (>75)."""
    valid_features = [f for f in features if f in df_subset.columns]
    corr = df_subset[valid_features + ["pm25_spike"]].corr()["pm25_spike"].drop("pm25_spike")
    return corr.sort_values(key=abs, ascending=False)


def main():
    df = load_data()

    # ---------------- Sidebar Filters ----------------
    st.sidebar.title("🎛️ Filter Controls")
    st.sidebar.markdown("Filter data across stations, seasons, and time ranges.")

    all_stations = sorted(df["station"].unique().tolist())
    selected_stations = st.sidebar.multiselect(
        "Select Station(s)",
        options=all_stations,
        default=all_stations,
    )
    if not selected_stations:
        st.sidebar.warning("Please select at least one station.")
        st.stop()

    min_date = df["datetime"].min().date()
    max_date = df["datetime"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    season_filter = st.sidebar.selectbox(
        "Season Filter",
        options=["All Seasons", "Winter (Dec–Feb)", "Non-Winter (Mar–Nov)"],
    )

    # Apply filters
    mask = (
        df["station"].isin(selected_stations)
        & (df["datetime"].dt.date >= start_date)
        & (df["datetime"].dt.date <= end_date)
    )
    if season_filter != "All Seasons":
        mask &= df["season"] == season_filter

    filtered_df = df.loc[mask].copy()

    if filtered_df.empty:
        st.warning("No data available for the selected filters.")
        st.stop()

    # ---------------- Header ----------------
    st.title("🌫️ Beijing Air Quality Analysis Dashboard (2013–2017)")
    st.caption(
        "Proyek Analisis Data — **Aquila Putra Njatakoesoema** (`quillywilly`) | "
        "Dataset: PRSA Beijing Air Quality (12 Monitoring Stations, 1 Mar 2013 – 28 Feb 2017)"
    )

    # ---------------- KPI Cards ----------------
    col1, col2, col3, col4 = st.columns(4)
    avg_pm25 = filtered_df["PM2.5"].mean()
    avg_pm10 = filtered_df["PM10"].mean()
    spike_hours = int(filtered_df["pm25_spike"].sum())
    spike_pct = filtered_df["pm25_spike"].mean() * 100

    col1.metric("Avg PM2.5 (µg/m³)", f"{avg_pm25:.2f}")
    col2.metric("Avg PM10 (µg/m³)", f"{avg_pm10:.2f}")
    col3.metric("PM2.5 Spike Hours (>75 µg/m³)", f"{spike_hours:,}")
    col4.metric("PM2.5 Spike Rate (%)", f"{spike_pct:.2f}%")

    st.divider()

    # ---------------- Tabs ----------------
    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Q1: PM2.5 Spike Drivers & Seasonality",
            "📈 Q2: Year-over-Year Pollutant Trends",
            "🗺️ Station Comparison & Raw Data",
        ]
    )

    # ========== TAB 1: QUESTION 1 ==========
    with tab1:
        st.subheader(
            "Q1: Meteorological & Pollutant Factors Correlated with PM2.5 Spikes (> 75 µg/m³)"
        )
        st.markdown(
            "Comparing **Winter (Dec–Feb)** vs **Non-Winter (Mar–Nov)** across monitoring stations "
            "to identify the strongest drivers of $\\text{PM}_{2.5}$ spikes for early warning systems."
        )

        # Spike rate by station & season
        spike_by_station_season = (
            filtered_df.groupby(["station", "season"])["pm25_spike"]
            .mean()
            .mul(100)
            .reset_index()
        )

        fig1, ax1 = plt.subplots(figsize=(11, 4.5))
        sns.barplot(
            data=spike_by_station_season,
            x="station",
            y="pm25_spike",
            hue="season",
            palette={"Winter (Dec–Feb)": "#1f77b4", "Non-Winter (Mar–Nov)": "#ff7f0e"},
            ax=ax1,
        )
        ax1.set_title("Percentage of Hours with PM2.5 > 75 µg/m³ by Station and Season")
        ax1.set_ylabel("Spike Rate (%)")
        ax1.set_xlabel("Station")
        ax1.tick_params(axis="x", rotation=30)
        ax1.legend(title="Season")
        plt.tight_layout()
        st.pyplot(fig1)

        # Correlation with PM2.5 spikes
        st.markdown("#### Correlation with PM2.5 Spike Frequency (> 75 µg/m³)")
        factor_cols = ["SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
        corr_winter = compute_correlation_with_spikes(
            filtered_df[filtered_df["season"] == "Winter (Dec–Feb)"], factor_cols
        )
        corr_non_winter = compute_correlation_with_spikes(
            filtered_df[filtered_df["season"] == "Non-Winter (Mar–Nov)"], factor_cols
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Winter (Dec–Feb)**")
            if not corr_winter.isna().all():
                fig_w, ax_w = plt.subplots(figsize=(6, 4))
                colors_w = ["#d62728" if v > 0 else "#2ca02c" for v in corr_winter.values]
                ax_w.barh(corr_winter.index[::-1], corr_winter.values[::-1], color=colors_w[::-1])
                ax_w.axvline(0, color="black", linewidth=0.8)
                ax_w.set_xlim(-1, 1)
                ax_w.set_xlabel("Pearson Correlation")
                plt.tight_layout()
                st.pyplot(fig_w)
            else:
                st.info("No Winter data in the current filter.")

        with c2:
            st.markdown("**Non-Winter (Mar–Nov)**")
            if not corr_non_winter.isna().all():
                fig_nw, ax_nw = plt.subplots(figsize=(6, 4))
                colors_nw = ["#d62728" if v > 0 else "#2ca02c" for v in corr_non_winter.values]
                ax_nw.barh(
                    corr_non_winter.index[::-1],
                    corr_non_winter.values[::-1],
                    color=colors_nw[::-1],
                )
                ax_nw.axvline(0, color="black", linewidth=0.8)
                ax_nw.set_xlim(-1, 1)
                ax_nw.set_xlabel("Pearson Correlation")
                plt.tight_layout()
                st.pyplot(fig_nw)
            else:
                st.info("No Non-Winter data in the current filter.")

    # ========== TAB 2: QUESTION 2 ==========
    with tab2:
        st.subheader("Q2: Year-over-Year (YoY) Pollutant & Particulate Trends (2013–2017)")
        pollutant_choice = st.selectbox(
            "Select Pollutant / Particulate",
            options=["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"],
            index=0,
        )

        # Annual average per station
        yearly = (
            filtered_df.groupby(["year", "station"])[pollutant_choice]
            .mean()
            .reset_index()
        )

        fig2, ax2 = plt.subplots(figsize=(11, 4.5))
        sns.lineplot(
            data=yearly,
            x="year",
            y=pollutant_choice,
            hue="station",
            marker="o",
            ax=ax2,
        )
        ax2.set_title(f"Annual Mean {pollutant_choice} Concentration by Station")
        ax2.set_ylabel(f"{pollutant_choice} (µg/m³)")
        ax2.set_xlabel("Year")
        ax2.set_xticks(sorted(yearly["year"].unique()))
        ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Station")
        plt.tight_layout()
        st.pyplot(fig2)

        # YoY % change table
        st.markdown(f"#### Year-over-Year Percentage Change — {pollutant_choice}")
        pivot_yoy = yearly.pivot(index="station", columns="year", values=pollutant_choice)
        pct_change = pivot_yoy.pct_change(axis=1) * 100
        st.dataframe(
            pct_change.style.format("{:+.2f}%", na_rep="—"),
            use_container_width=True,
        )

    # ========== TAB 3: OVERVIEW & RAW DATA ==========
    with tab3:
        st.subheader("Station Summary Statistics")
        summary_cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "WSPM"]
        station_summary = (
            filtered_df.groupby("station")[summary_cols]
            .mean()
            .round(2)
            .reset_index()
        )
        st.dataframe(station_summary, use_container_width=True)

        st.subheader("Sample Filtered Data")
        st.dataframe(filtered_df.head(100), use_container_width=True)


if __name__ == "__main__":
    main()