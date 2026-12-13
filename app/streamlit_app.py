"""Interactive Executive & ML Engineering Decision Console for DoorDash ETA Prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.economics import analytical_newsvendor_quantile, compute_order_economics

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
ARTIFACTS_DIR = REPORTS_DIR / "artifacts"

st.set_page_config(
    page_title="DoorDash ETA — Executive P&L & ML Engineering Console",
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
    st.title("DoorDash Delivery-Time Prediction: Executive P&L & ML Engineering Console")
    st.caption(
        "Physics-structured ETA prediction, Newsvendor asymmetric promise optimization, "
        "Mondrian (weather-stratified) CQR intervals, MLOps latency/drift audit, and SHAP explainability."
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

    # Sidebar Executive KPIs
    aug_m = model_results["august_holdout_metrics"]
    uq_m = model_results["uncertainty_quantification"]
    econ_m = model_results["business_unit_economics"]
    opt_tau = econ_m["quantile_sweep"]["selected_optimal_tau"]
    base_1m = econ_m["august_strategy_comparison"]["Flat Mean (Status Quo)"]["total_cost_per_1m_orders_usd"]
    opt_1m = econ_m["august_strategy_comparison"][f"Optimal Promise (τ*={opt_tau:.2f})"]["total_cost_per_1m_orders_usd"]

    st.sidebar.header("Executive Snapshot (Aug Holdout)")
    st.sidebar.metric(
        "Champion MAE (Physics-Huber)",
        f"{aug_m['model_a_physics_huber']['mae']['estimate']:.2f} min",
        delta=f"{aug_m['model_a_physics_huber']['mae']['estimate'] - aug_m['baseline_mean']['mae']['estimate']:.2f}m vs Mean",
        delta_color="inverse",
    )
    st.sidebar.metric(
        "Annualized P&L Lift (per 1M Orders)",
        f"${(base_1m - opt_1m):,.0f}",
        help=f"Out-of-sample savings at profit-optimal promise tau*={opt_tau:.2f} vs Flat Mean status quo.",
    )
    st.sidebar.metric(
        "Severe SLA Breaches (>10m Late)",
        f"{100.0 * econ_m['august_strategy_comparison'][f'Optimal Promise (τ*={opt_tau:.2f})']['severe_sla_breach_rate_gt_10m']:.2f}%",
        delta=f"Down from {100.0 * econ_m['august_strategy_comparison']['Flat Mean (Status Quo)']['severe_sla_breach_rate_gt_10m']:.1f}%",
        delta_color="inverse",
    )
    st.sidebar.metric(
        "Mondrian CQR 80% Coverage",
        f"{100.0 * uq_m['august_mondrian_cqr_80pct_pi']['coverage']:.1f}%",
        help=f"Width: {uq_m['august_mondrian_cqr_80pct_pi']['mean_width']:.2f} min (Target 80.0%)",
    )

    tab_exec, tab_pareto, tab_order, tab_global, tab_errors = st.tabs(
        [
            "1. Executive P&L Simulator",
            "2. Model Tier Pareto & MLOps",
            "3. Order-Level Explainer",
            "4. Physics, Mondrian CQR & Drift",
            "5. Incident Taxonomy & Myth-Busting",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Executive P&L & Decision Theory Simulator
    # ------------------------------------------------------------------
    with tab_exec:
        st.subheader("Boardroom Unit-Economics Simulator (Newsvendor Asymmetric Loss)")
        st.markdown(
            "Adjust DoorDash operational cost assumptions below to recompute live **$/1M orders P&L impact**, "
            "**optimal checkout ETA quantile** ($\\tau^* = c_{\\text{late}} / (c_{\\text{late}} + c_{\\text{pad}})$), "
            "and **annual metro-scale ROI** on validation orders."
        )
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            c_pad = st.slider("Checkout Padding Cost ($/min)", 0.010, 0.060, 0.025, 0.005)
        with s2:
            c_late = st.slider("Mild Lateness Cost ($/min)", 0.030, 0.200, 0.080, 0.010)
        with s3:
            c_sla = st.slider("Severe SLA (>10m) Penalty ($)", 1.50, 10.00, 4.50, 0.50)
        with s4:
            annual_millions = st.slider("Annual Metro Volume (M orders)", 1, 100, 20, 1)

        live_cfg = {
            "cost_per_pad_min": c_pad,
            "cost_per_late_min": c_late,
            "severe_sla_minutes": 10.0,
            "severe_sla_penalty_usd": c_sla,
            "moderate_late_minutes": 5.0,
        }
        y_val_arr = val_df["actual_minutes"].to_numpy()
        flat_mean_val = np.full_like(y_val_arr, y_val_arr.mean())
        pt_champ_val = val_df["champion_predicted_minutes"].to_numpy() if "champion_predicted_minutes" in val_df.columns else val_df["predicted_minutes"].to_numpy()

        tau_candidates = [0.5, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
        live_rows = []
        for tau in tau_candidates:
            col = f"q_{tau:.1f}" if abs(tau * 10 - round(tau * 10)) < 1e-9 else f"q_{tau:.2f}"
            if col in val_df.columns:
                ev = compute_order_economics(y_val_arr, val_df[col].to_numpy(), config=live_cfg)
                ev["tau"] = tau
                live_rows.append(ev)
        live_df = pd.DataFrame(live_rows)
        best_live = live_df.loc[live_df["total_cost_per_order_usd"].idxmin()]
        base_live = compute_order_economics(y_val_arr, flat_mean_val, config=live_cfg)
        pt_live = compute_order_economics(y_val_arr, pt_champ_val, config=live_cfg)

        savings_1m = base_live["total_cost_per_1m_orders_usd"] - best_live["total_cost_per_1m_orders_usd"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Analytical Newsvendor τ*", f"{analytical_newsvendor_quantile(c_late, c_pad):.2f}")
        k2.metric("Live Optimal Promise τ*", f"{best_live['tau']:.2f}")
        k3.metric("Savings per 1M Orders", f"${savings_1m:,.0f}")
        k4.metric(f"Annualized Value ({annual_millions}M ord)", f"${savings_1m * annual_millions / 1e6:,.2f}M / yr")

        p1, p2 = st.columns(2)
        with p1:
            fig_u = px.line(
                live_df,
                x="tau",
                y="total_cost_per_1m_orders_usd",
                markers=True,
                title="Live Asymmetric Cost Curve ($ per 1M Orders vs. Promise Quantile τ)",
                labels={"tau": "Customer-Facing ETA Quantile (τ)", "total_cost_per_1m_orders_usd": "Total Cost ($ / 1M Orders)"},
            )
            fig_u.add_vline(x=float(best_live["tau"]), line_dash="dash", line_color="red")
            st.plotly_chart(fig_u, use_container_width=True)

        with p2:
            st.markdown("#### August Holdout CFO Sensitivity Matrix (3×3 Stress Test)")
            sens_df = pd.DataFrame(econ_m["cfo_sensitivity_matrix"])[
                [
                    "conversion_scenario",
                    "sla_scenario",
                    "savings_vs_baseline_per_1m_usd",
                    "savings_vs_point_l1_per_1m_usd",
                ]
            ].copy()
            sens_df["savings_vs_baseline_per_1m_usd"] = sens_df["savings_vs_baseline_per_1m_usd"].map(lambda v: f"${v:,.0f}")
            sens_df["savings_vs_point_l1_per_1m_usd"] = sens_df["savings_vs_point_l1_per_1m_usd"].map(lambda v: f"${v:,.0f}")
            st.dataframe(sens_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Tab 2: Model Tier Pareto & MLOps Production Readiness
    # ------------------------------------------------------------------
    with tab_pareto:
        st.subheader("Cost-Effective ML Architecture: Accuracy vs. Latency, Memory & Noise Floor")
        bench_df = pd.DataFrame(model_results["mlops_readiness"]["model_tier_efficiency_benchmarks"])
        floor_m = model_results["bayes_noise_floor"]

        b1, b2, b3 = st.columns(3)
        b1.metric("Normal-Regime Residual SD", f"{floor_m['normal_regime_residual_sd_min']:.2f} min")
        b2.metric("Gaussian Bayes MAE Floor", f"{floor_m['theoretical_gaussian_mae_floor_min']:.2f} min")
        b3.metric("Champion Non-Incident Aug MAE", f"{floor_m['champion_august_non_incident_mae_min']:.2f} min")

        fig_par = px.scatter(
            bench_df,
            x="single_order_p99_ms",
            y="august_mae",
            size="artifact_size_kb",
            color="short_label",
            text="short_label",
            log_x=True,
            title="August Holdout MAE vs. Single-Order p99 Latency (Bubble Size = Model Artifact KB)",
            labels={"single_order_p99_ms": "Single-Order p99 Latency (ms, log scale)", "august_mae": "August Holdout MAE (min)"},
        )
        fig_par.add_hline(
            y=floor_m["theoretical_gaussian_mae_floor_min"],
            line_dash="dash",
            line_color="red",
            annotation_text="Theoretical Gaussian Noise Floor",
        )
        fig_par.update_traces(textposition="top center")
        st.plotly_chart(fig_par, use_container_width=True)

        st.dataframe(
            bench_df[
                [
                    "model",
                    "july_mae",
                    "august_mae",
                    "single_order_p50_ms",
                    "single_order_p99_ms",
                    "throughput_orders_per_sec",
                    "artifact_size_kb",
                    "fit_seconds",
                ]
            ].round(3),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Online Rollout Blueprint: SUTVA-Safe Switchback A/B Power Analysis")
        sb = model_results["mlops_readiness"]["switchback_ab_experiment_design"]
        sb1, sb2, sb3 = st.columns(3)
        sb1.metric("Randomization Unit", "1h × Zone Switchback")
        sb2.metric("Cluster Design Effect (VIF)", f"{sb['design_effect_vif']:.2f}×")
        sb3.metric(
            "Required Runtime (MAE MDE=0.20m)",
            f"{sb['mae_experiment']['estimated_days_across_5_zones_14h_day']} days",
            help=f"{sb['mae_experiment']['switchback_orders_per_arm']:,} orders/arm across 5 city zones",
        )

    # ------------------------------------------------------------------
    # Tab 3: Order-level explainer
    # ------------------------------------------------------------------
    with tab_order:
        st.subheader("Order-Level Prediction, Optimal Promise, Mondrian CQR & Local SHAP")
        col_filter, col_pick = st.columns([1, 2])
        with col_filter:
            filter_mode = st.radio(
                "Filter validation orders",
                ["All July Orders", "Top-10 Largest Residuals", "Outside 80% Mondrian Interval"],
            )

        lo_col = "pi80_low_mondrian" if "pi80_low_mondrian" in val_df.columns else "pi80_low_cqr"
        hi_col = "pi80_high_mondrian" if "pi80_high_mondrian" in val_df.columns else "pi80_high_cqr"

        if filter_mode == "Top-10 Largest Residuals":
            top_ids = [r["order_id"] for r in model_results["shap_explainability"]["top10_errors"]]
            candidate_df = val_df[val_df["order_id"].isin(top_ids)].sort_values("abs_error", ascending=False)
        elif filter_mode == "Outside 80% Mondrian Interval":
            outside = (val_df["actual_minutes"] < val_df[lo_col]) | (val_df["actual_minutes"] > val_df[hi_col])
            candidate_df = val_df[outside].sort_values("abs_error", ascending=False)
        else:
            candidate_df = val_df.sort_values("order_id")

        with col_pick:
            selected_oid = st.selectbox(
                "Select order_id",
                options=candidate_df["order_id"].tolist(),
                format_func=lambda oid: (
                    f"Order {oid} | actual={val_df.loc[val_df['order_id']==oid, 'actual_minutes'].iloc[0]:.0f}m "
                    f"| champion={val_df.loc[val_df['order_id']==oid, 'champion_predicted_minutes' if 'champion_predicted_minutes' in val_df.columns else 'predicted_minutes'].iloc[0]:.1f}m"
                ),
            )

        row = val_df[val_df["order_id"] == selected_oid].iloc[0]
        idx = order_to_idx[int(selected_oid)]
        sv = shap_values[idx]
        x_row = X_trans[idx]
        champ_pred = row["champion_predicted_minutes"] if "champion_predicted_minutes" in val_df.columns else row["predicted_minutes"]
        opt_pred = row["optimal_promise_minutes"] if "optimal_promise_minutes" in val_df.columns else row["q_0.8"]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Actual Time", f"{row['actual_minutes']:.1f} min")
        m2.metric("Champion Point ETA", f"{champ_pred:.1f} min", delta=f"{row['actual_minutes'] - champ_pred:+.1f}m err")
        m3.metric(f"Optimal Promise (τ*={opt_tau:.2f})", f"{opt_pred:.1f} min")
        m4.metric("80% Mondrian CQR", f"[{row[lo_col]:.1f}, {row[hi_col]:.1f}]")
        inside = row[lo_col] <= row["actual_minutes"] <= row[hi_col]
        m5.metric("Inside 80% Interval", "Yes" if inside else "No")

        st.markdown(
            f"**Order context:** `{row['order_placed_at']}` | Zone: `{row['city_zone']}` | "
            f"Vehicle: `{row['courier_vehicle']}` | Distance: `{row['distance_km']:.1f} km` | "
            f"Prep avg: `{row['restaurant_avg_prep_minutes']:.1f} min` | Items: `{int(row['items_count'])}` | "
            f"Weather: `{row['weather'] if pd.notna(row['weather']) else 'missing'}`"
        )

        order = np.argsort(np.abs(sv))[::-1]
        top_k = order[:12]
        other_sum = float(sv[order[12:]].sum()) if len(order) > 12 else 0.0
        wf_names = [f"{feature_names[k]} ({x_row[k]:.2f})" for k in top_k]
        wf_vals = [float(sv[k]) for k in top_k]
        if len(order) > 12:
            wf_names.append("Other features")
            wf_vals.append(other_sum)

        wf_names_rev = wf_names[::-1]
        wf_vals_rev = wf_vals[::-1]
        wf_fig = go.Figure(
            go.Bar(
                x=wf_vals_rev,
                y=wf_names_rev,
                orientation="h",
                marker_color=["#d62728" if v > 0 else "#1f77b4" for v in wf_vals_rev],
                text=[f"{v:+.2f}m" for v in wf_vals_rev],
                textposition="outside",
            )
        )
        wf_fig.update_layout(
            title=f"Local SHAP Contributions (GBDT Challenger: Base {base_value:.2f}m -> {base_value + sv.sum():.2f}m)",
            xaxis_title="SHAP contribution (minutes)",
            height=450,
            margin=dict(l=220, r=40, t=55, b=40),
        )
        st.plotly_chart(wf_fig, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 4: Global Physics, Mondrian CQR & PSI Drift Monitor
    # ------------------------------------------------------------------
    with tab_global:
        st.subheader("Spatial-Modal Speed Physics, Subgroup Calibration & Production Drift")
        c1, c2 = st.columns(2)
        with c1:
            zv_dict = eda_stats["phase_1_4_geometry_temporal_staleness"].get("zone_vehicle_median_speed_kmh", {})
            if zv_dict:
                zv_df = pd.DataFrame(zv_dict).T
                fig_zv = px.imshow(
                    zv_df,
                    text_auto=".1f",
                    color_continuous_scale="YlGnBu",
                    title="Median Effective Speed (km/h): City Zone × Vehicle",
                    labels=dict(x="Vehicle", y="City Zone", color="Speed (km/h)"),
                )
                st.plotly_chart(fig_zv, use_container_width=True)

        with c2:
            sub_w = pd.DataFrame(uq_m["august_subgroup_calibration"]["weather"])
            fig_mcqr = go.Figure()
            fig_mcqr.add_trace(
                go.Bar(name="Marginal CQR", x=sub_w["slice_value"], y=100.0 * sub_w["marginal_cqr_coverage"], marker_color="#4c78a8")
            )
            if "mondrian_cqr_coverage" in sub_w.columns:
                fig_mcqr.add_trace(
                    go.Bar(name="Mondrian CQR", x=sub_w["slice_value"], y=100.0 * sub_w["mondrian_cqr_coverage"], marker_color="#2ca02c")
                )
            fig_mcqr.add_hline(y=80.0, line_dash="dash", line_color="red")
            fig_mcqr.update_layout(
                barmode="group",
                title="August Holdout Coverage by Weather: Marginal vs. Mondrian CQR",
                yaxis_title="Empirical 80% Coverage (%)",
                yaxis_range=[55, 95],
            )
            st.plotly_chart(fig_mcqr, use_container_width=True)

        st.markdown("### Production Covariate Drift Monitor (PSI vs. March–June Training Reference)")
        drift_tabs = st.columns(3)
        for col_ui, split_key in zip(drift_tabs, ["july_validation", "august_holdout", "deliveries_test"]):
            d_info = model_results["mlops_readiness"]["covariate_drift_psi_ks"][split_key]
            with col_ui:
                st.metric(
                    f"{split_key} Max PSI",
                    f"{d_info['max_psi']:.4f}",
                    delta=d_info["overall_status"].upper(),
                    delta_color="off",
                )
                st.dataframe(
                    pd.DataFrame(d_info["features"])[["feature", "psi", "status"]].round(4),
                    use_container_width=True,
                    hide_index=True,
                )

    # ------------------------------------------------------------------
    # Tab 5: Incident Taxonomy & Scientific Refutation
    # ------------------------------------------------------------------
    with tab_errors:
        st.subheader("Scientific Refutation of Confounded Restaurant Bias & Acute Incident Audit")
        p14 = eda_stats["phase_1_4_geometry_temporal_staleness"]
        r1, r2, r3 = st.columns(3)
        r1.metric(
            "Naive Restaurant ANOVA (Confounded)",
            f"F = {p14['restaurant_residual_anova_f']:.2f}",
            delta=f"p = {p14['restaurant_residual_anova_p']:.2e}",
            delta_color="off",
        )
        r2.metric(
            "Controlled Physics Restaurant ANOVA",
            f"F = {p14['controlled_restaurant_residual_anova_f']:.2f}",
            delta=f"p = {p14['controlled_restaurant_residual_anova_p']:.3f} (Null!)",
            delta_color="off",
        )
        r3.metric(
            "Mar–Jun vs Aug Restaurant Persistence",
            f"r = {p14['controlled_restaurant_mar_jun_vs_aug_r']:+.3f}",
            delta=f"p = {p14['controlled_restaurant_mar_jun_vs_aug_p']:.3f} (Zero Carryover)",
            delta_color="off",
        )
        st.info(
            "**Why this matters for DoorDash Roadmap:** Naive residual diagnostics blamed static restaurant bias "
            "(p = 3.5e-75) because each restaurant is fixed to a `city_zone` whose car/bike speeds differ 2×. "
            "Once spatial-modal speed physics is modeled, static restaurant bias disappears (p = 0.81). "
            "The remaining 0.6% extreme tail (+50 to +100m spikes) are **acute real-time shocks** — proving Q3 "
            "engineering budget belongs on **live kitchen queue telemetry**, not static restaurant overrides."
        )

        y_col = "champion_predicted_minutes" if "champion_predicted_minutes" in val_df.columns else "predicted_minutes"
        err_fig = px.scatter(
            val_df,
            x="actual_minutes",
            y=y_col,
            color="courier_vehicle",
            hover_data=["order_id", "distance_km", "restaurant_avg_prep_minutes", "weather", "city_zone", "abs_error"],
            opacity=0.6,
            title="July Validation: Champion Predicted vs. Actual Delivery Time",
        )
        lims = [float(val_df["actual_minutes"].min()), float(val_df["actual_minutes"].max())]
        err_fig.add_trace(
            go.Scatter(x=lims, y=lims, mode="lines", name="Perfect Prediction (y=x)", line=dict(color="black", dash="dash"))
        )
        st.plotly_chart(err_fig, use_container_width=True)

        st.markdown("### Top-10 Largest Residuals & Incident Taxonomy")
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
        st.dataframe(top10_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
