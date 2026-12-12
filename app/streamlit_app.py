"""Phase 10: Interactive Streamlit Decision & Explainability Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
ARTIFACTS_DIR = REPORTS_DIR / "artifacts"

st.set_page_config(
    page_title="DoorDash ETA Decision & SHAP Explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_dashboard_data():
    val_df = pd.read_csv(ARTIFACTS_DIR / "val_predictions_and_meta.csv")
    with np.load(ARTIFACTS_DIR / "val_shap_bundle.npz", allow_pickle=True) as npz:
        shap_bundle = {k: npz[k] for k in npz.files}
    with open(REPORTS_DIR / "model_results.json", "r", encoding="utf-8") as f:
        model_results = json.load(f)
    with open(REPORTS_DIR / "eda_stats.json", "r", encoding="utf-8") as f:
        eda_stats = json.load(f)
    return val_df, shap_bundle, model_results, eda_stats


def main() -> None:
    st.title("DoorDash Delivery-Time Prediction: Decision & Explainability Console")
    st.caption(
        "Pre-placement ETA prediction, asymmetric promise calibration (tau=0.8), "
        "CQR 80% uncertainty intervals, and SHAP audit on the July temporal validation split."
    )

    if not (ARTIFACTS_DIR / "val_predictions_and_meta.csv").exists():
        st.error("Validation artifacts not found. Run `python -m src.train` first.")
        return

    val_df, shap_npz, model_results, eda_stats = load_dashboard_data()
    shap_values = shap_npz["shap_values"]
    X_trans = shap_npz["X_transformed"]
    feature_names: List[str] = [str(x) for x in shap_npz["feature_names"]]
    base_value = float(shap_npz["base_value"][0])
    order_ids = shap_npz["order_ids"]
    order_to_idx: Dict[int, int] = {int(oid): i for i, oid in enumerate(order_ids)}

    # Sidebar KPI summary
    july_m = model_results["july_validation_metrics"]
    cqr_m = model_results["uncertainty_quantification"]
    st.sidebar.header("Validation Snapshot (July)")
    st.sidebar.metric("HistGBR MAE", f"{july_m['model_b_histgbr_l1']['mae']['estimate']:.2f} min")
    st.sidebar.metric("Physics Baseline MAE", f"{july_m['baseline_physics']['mae']['estimate']:.2f} min")
    st.sidebar.metric("Mean Baseline MAE", f"{july_m['baseline_mean']['mae']['estimate']:.2f} min")
    st.sidebar.metric(
        "August Holdout CQR Coverage",
        f"{100.0 * cqr_m['august_cqr_80pct_pi']['coverage']:.1f}%",
        help="Target nominal coverage is 80.0%",
    )

    tab1, tab2, tab3 = st.tabs(
        ["Order-Level Explainer", "Global Dashboard", "Error Explorer"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Order-level explainer
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Order-Level Prediction, 80% CQR Interval & Local SHAP Waterfall")
        col_filter, col_pick = st.columns([1, 2])
        with col_filter:
            filter_mode = st.radio(
                "Filter validation orders",
                ["All July Orders", "Top-10 Largest Residuals", "Outside 80% Interval"],
            )

        if filter_mode == "Top-10 Largest Residuals":
            top_ids = [r["order_id"] for r in model_results["shap_explainability"]["top10_errors"]]
            candidate_df = val_df[val_df["order_id"].isin(top_ids)].sort_values("abs_error", ascending=False)
        elif filter_mode == "Outside 80% Interval":
            outside = (val_df["actual_minutes"] < val_df["pi80_low_cqr"]) | (
                val_df["actual_minutes"] > val_df["pi80_high_cqr"]
            )
            candidate_df = val_df[outside].sort_values("abs_error", ascending=False)
        else:
            candidate_df = val_df.sort_values("order_id")

        with col_pick:
            selected_oid = st.selectbox(
                "Select order_id",
                options=candidate_df["order_id"].tolist(),
                format_func=lambda oid: (
                    f"Order {oid} | actual={val_df.loc[val_df['order_id']==oid, 'actual_minutes'].iloc[0]:.0f}m "
                    f"| pred={val_df.loc[val_df['order_id']==oid, 'predicted_minutes'].iloc[0]:.1f}m"
                ),
            )

        row = val_df[val_df["order_id"] == selected_oid].iloc[0]
        idx = order_to_idx[int(selected_oid)]
        sv = shap_values[idx]
        x_row = X_trans[idx]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Actual Time", f"{row['actual_minutes']:.1f} min")
        m2.metric("Point Prediction", f"{row['predicted_minutes']:.1f} min", delta=f"{row['actual_minutes'] - row['predicted_minutes']:+.1f}m actual-pred")
        m3.metric("Conservative ETA (tau=0.8)", f"{row['q_0.8']:.1f} min")
        m4.metric("80% CQR Interval", f"[{row['pi80_low_cqr']:.1f}, {row['pi80_high_cqr']:.1f}]")
        inside = row["pi80_low_cqr"] <= row["actual_minutes"] <= row["pi80_high_cqr"]
        m5.metric("Inside 80% Interval", "Yes" if inside else "No")

        st.markdown(
            f"**Order context:** `{row['order_placed_at']}` | Zone: `{row['city_zone']}` | "
            f"Vehicle: `{row['courier_vehicle']}` | Distance: `{row['distance_km']:.1f} km` | "
            f"Prep avg: `{row['restaurant_avg_prep_minutes']:.1f} min` | Items: `{int(row['items_count'])}` | "
            f"Weather: `{row['weather'] if pd.notna(row['weather']) else 'missing'}`"
        )

        # Waterfall Plotly chart (top 12 absolute contributors + remaining sum)
        order = np.argsort(np.abs(sv))[::-1]
        top_k = order[:12]
        other_sum = float(sv[order[12:]].sum()) if len(order) > 12 else 0.0

        wf_names = [f"{feature_names[k]} ({x_row[k]:.2f})" for k in top_k]
        wf_vals = [float(sv[k]) for k in top_k]
        if len(order) > 12:
            wf_names.append("Other features")
            wf_vals.append(other_sum)

        # Reverse so largest impact is at top
        wf_names_rev = wf_names[::-1]
        wf_vals_rev = wf_vals[::-1]
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in wf_vals_rev]

        wf_fig = go.Figure(
            go.Bar(
                x=wf_vals_rev,
                y=wf_names_rev,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.2f}m" for v in wf_vals_rev],
                textposition="outside",
            )
        )
        wf_fig.update_layout(
            title=f"Local SHAP Contributions (Base E[f(X)] = {base_value:.2f} min -> Model Output = {base_value + sv.sum():.2f} min)",
            xaxis_title="SHAP contribution (minutes)",
            height=460,
            margin=dict(l=220, r=40, t=55, b=40),
        )
        st.plotly_chart(wf_fig, use_container_width=True)
        st.caption("Disclaimer: SHAP values describe the trained model's predictions, not causal intervention effects.")

    # ------------------------------------------------------------------
    # Tab 2: Global dashboard
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Global SHAP Importance, Dependence & Spatial-Temporal MAE")
        c1, c2 = st.columns(2)

        with c1:
            mean_abs = np.abs(shap_values).mean(axis=0)
            top_idx = np.argsort(mean_abs)[::-1][:15]
            beeswarm_rows = []
            rng = np.random.default_rng(42)
            sample_rows = rng.choice(len(val_df), size=min(600, len(val_df)), replace=False)
            for rank_pos, j in enumerate(top_idx[::-1]):
                fname = feature_names[j]
                fvals = X_trans[sample_rows, j]
                f_min, f_max = np.min(fvals), np.max(fvals)
                norm_val = (fvals - f_min) / (f_max - f_min + 1e-9)
                y_jitter = rank_pos + rng.uniform(-0.26, 0.26, size=len(sample_rows))
                for r_i, s_i in enumerate(sample_rows):
                    beeswarm_rows.append(
                        {
                            "feature": fname,
                            "y_pos": float(y_jitter[r_i]),
                            "shap_value": float(shap_values[s_i, j]),
                            "feature_norm": float(norm_val[r_i]),
                        }
                    )
            bs_df = pd.DataFrame(beeswarm_rows)
            bs_scatter = go.Figure(
                go.Scatter(
                    x=bs_df["shap_value"],
                    y=bs_df["y_pos"],
                    text=bs_df["feature"],
                    hovertemplate="<b>%{text}</b><br>SHAP: %{x:+.2f}m<extra></extra>",
                    mode="markers",
                    marker=dict(
                        size=5,
                        opacity=0.6,
                        color=bs_df["feature_norm"],
                        colorscale="RdBu_r",
                        colorbar=dict(title="Feature Value (scaled)"),
                    ),
                )
            )
            bs_scatter.update_layout(
                title="Global SHAP Beeswarm (Top 15 Features, Sample n=600)",
                xaxis_title="SHAP value (impact on predicted minutes)",
                yaxis=dict(
                    tickmode="array",
                    tickvals=list(range(len(top_idx))),
                    ticktext=[feature_names[j] for j in top_idx[::-1]],
                ),
                height=520,
                margin=dict(l=180),
            )
            st.plotly_chart(bs_scatter, use_container_width=True)

        with c2:
            val_heat = val_df.copy()
            val_heat["hour_bucket"] = pd.cut(
                pd.to_datetime(val_heat["order_placed_at"]).dt.hour,
                bins=[9, 11, 14, 17, 21, 24],
                labels=["10-11", "12-14 (Lunch)", "15-17", "18-21 (Dinner)", "22-23"],
            )
            piv = val_heat.pivot_table(
                index="city_zone",
                columns="hour_bucket",
                values="abs_error",
                aggfunc="mean",
                observed=False,
            )
            hm_fig = px.imshow(
                piv,
                text_auto=".2f",
                color_continuous_scale="YlOrRd",
                title="Validation MAE Heatmap (min): City Zone x Hour Bucket",
                labels=dict(x="Hour Bucket", y="City Zone", color="MAE (min)"),
            )
            hm_fig.update_layout(height=520)
            st.plotly_chart(hm_fig, use_container_width=True)

        st.markdown("### SHAP Dependence Explorer")
        d1, d2 = st.columns(2)
        default_x = feature_names.index("distance_km") if "distance_km" in feature_names else 0
        default_c = feature_names.index("is_bad_weather") if "is_bad_weather" in feature_names else 1
        with d1:
            dep_feat = st.selectbox("Primary feature", feature_names, index=default_x)
        with d2:
            color_feat = st.selectbox("Color interaction feature", feature_names, index=default_c)

        j_x = feature_names.index(dep_feat)
        j_c = feature_names.index(color_feat)
        dep_fig = px.scatter(
            x=X_trans[:, j_x],
            y=shap_values[:, j_x],
            color=X_trans[:, j_c],
            color_continuous_scale="Viridis",
            opacity=0.55,
            labels={"x": f"{dep_feat} (standardized)", "y": f"SHAP({dep_feat}) [min]", "color": color_feat},
            title=f"SHAP Dependence: {dep_feat} colored by {color_feat}",
        )
        st.plotly_chart(dep_fig, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 3: Error explorer
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Predicted vs Actual Scatter & Residual Taxonomy")
        err_fig = px.scatter(
            val_df,
            x="actual_minutes",
            y="predicted_minutes",
            color="courier_vehicle",
            hover_data={
                "order_id": True,
                "distance_km": ":.2f",
                "restaurant_avg_prep_minutes": ":.1f",
                "weather": True,
                "city_zone": True,
                "abs_error": ":.2f",
                "top_shap_feature": True,
                "top_shap_value": ":.2f",
            },
            opacity=0.6,
            title="Validation Orders: Predicted vs Actual Delivery Time (colored by Vehicle)",
        )
        lims = [float(val_df["actual_minutes"].min()), float(val_df["actual_minutes"].max())]
        err_fig.add_trace(
            go.Scatter(
                x=lims,
                y=lims,
                mode="lines",
                name="Perfect Prediction (y=x)",
                line=dict(color="black", dash="dash"),
            )
        )
        err_fig.update_layout(height=540)
        st.plotly_chart(err_fig, use_container_width=True)

        st.markdown("### Top-10 Largest Residuals & Error Taxonomy")
        top10_df = pd.DataFrame(model_results["shap_explainability"]["top10_errors"])[
            [
                "rank",
                "order_id",
                "actual_minutes",
                "predicted_minutes",
                "residual_actual_minus_pred",
                "distance_km",
                "restaurant_avg_prep_minutes",
                "weather",
                "city_zone",
                "error_category",
                "taxonomy_reason",
            ]
        ]
        st.dataframe(top10_df, use_container_width=True)


if __name__ == "__main__":
    main()
