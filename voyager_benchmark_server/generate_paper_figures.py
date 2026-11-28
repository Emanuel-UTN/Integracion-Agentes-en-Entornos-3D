import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

from config import RESULTS_DIR, RUNS_DIR

plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10
sns.set_style("whitegrid")

SCENARIO_ORDER = [
    "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10",
    "V1", "V2", "V3", "V4",
]
AGENT_PREFERRED_ORDER = ["A0", "A1a", "A1b", "A2", "A3", "A4", "A5", "A6", "A7", "A7_Lite"]


def load_combined_runs(run_ids):
    frames = []
    for rid in run_ids:
        csv_path = RUNS_DIR / rid / "benchmark_summary.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"No se encontró {csv_path}")
        part = pd.read_csv(csv_path)
        part["source_run"] = rid
        frames.append(part)

    df = pd.concat(frames, ignore_index=True)
    df["success_int"] = df["success"].astype(str).str.lower().eq("true").astype(int)
    df["task_key"] = (
        df["scenario_id"].astype(str)
        + "_s" + df["seed"].astype(str)
        + "_e" + df["episode_index"].astype(str)
    )
    # Si un agente aparece en dos runs, conserva el más reciente
    df = df.drop_duplicates(subset=["agent_id", "task_key"], keep="last").reset_index(drop=True)

    present = list(df["agent_id"].unique())
    agents = [a for a in AGENT_PREFERRED_ORDER if a in present] + sorted(
        a for a in present if a not in AGENT_PREFERRED_ORDER
    )
    scenarios = [s for s in SCENARIO_ORDER if s in set(df["scenario_id"].unique())]
    return df, agents, scenarios


def compute_pareto_frontier(agg_df: pd.DataFrame):
    """Devuelve índices de puntos no dominados (minimizar tokens, maximizar SPL)."""
    ordered = agg_df.sort_values("tokens")
    frontier = []
    best_spl = -1.0
    for aid, row in ordered.iterrows():
        if row["spl"] > best_spl + 1e-6:
            frontier.append(aid)
            best_spl = row["spl"]
    return frontier


def plot_fig1_overall(df, agents, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(max(13, len(agents) * 1.55), 5.3))
    x = np.arange(len(agents))
    w = 0.27

    def get_vals(col, scale=1.0):
        all_v = [df[df["agent_id"] == a][col].mean() * scale for a in agents]
        e_v = [df[(df["agent_id"] == a) & (~df["scenario_id"].str.startswith("V"))][col].mean() * scale for a in agents]
        v_v = [df[(df["agent_id"] == a) & (df["scenario_id"].str.startswith("V"))][col].mean() * scale for a in agents]
        return all_v, e_v, v_v

    s_all, s_e, s_v = get_vals("success_int", 100.0)
    b1 = axes[0].bar(x - w, s_all, width=w, label="Global (N=60)", color="#1f4e79")
    axes[0].bar(x, s_e, width=w, label="E1–E10 (N=39)", color="#4ea72e")
    axes[0].bar(x + w, s_v, width=w, label="Inéditos V1–V4 (N=21)", color="#e97132")
    axes[0].set_title("Tasa de Éxito (%) — Global vs. Base vs. Inéditos", fontweight="bold", pad=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(agents, fontweight="bold")
    axes[0].set_ylabel("Tasa de Éxito (%)")
    axes[0].set_ylim(0, 116)
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True)
    for bar in b1:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1f4e79",
        )

    spl_all, spl_e, spl_v = get_vals("spl", 1.0)
    b4 = axes[1].bar(x - w, spl_all, width=w, label="Global (N=60)", color="#1f4e79")
    axes[1].bar(x, spl_e, width=w, label="E1–E10 (N=39)", color="#4ea72e")
    axes[1].bar(x + w, spl_v, width=w, label="Inéditos V1–V4 (N=21)", color="#e97132")
    axes[1].set_title("SPL Medio — Global vs. Base vs. Inéditos", fontweight="bold", pad=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(agents, fontweight="bold")
    axes[1].set_ylabel("SPL Medio (0.0 – 1.0)")
    axes[1].set_ylim(0, 1.14)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)
    for bar in b4:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1f4e79",
        )

    plt.tight_layout()
    plt.savefig(out_dir / "fig1_overall_performance.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_pareto(df, agents, out_dir: Path):
    agg = df.groupby("agent_id").agg(
        succ=("success_int", lambda s: s.mean() * 100),
        spl=("spl", "mean"),
        tokens=("tokens_total", "mean"),
        lat=("cognitive_latency_total_s", "mean"),
    ).reindex(agents)

    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    sc = ax.scatter(
        agg["tokens"], agg["spl"],
        s=agg["succ"] * 6.5,
        c=agg["lat"],
        cmap="viridis_r",
        edgecolors="black",
        linewidth=1.2,
        alpha=0.92,
        zorder=4,
    )

    frontier_ids = compute_pareto_frontier(agg)
    if len(frontier_ids) >= 2:
        pts = agg.loc[frontier_ids].sort_values("tokens")
        ax.plot(
            pts["tokens"], pts["spl"],
            linestyle="--", color="#c0392b", linewidth=1.8,
            label="Frontera de Pareto (Tokens vs. SPL)", zorder=3,
        )

    # Desplazamientos adaptativos para evitar solapamientos
    preset_offsets = {
        "A0": (14, -26),
        "A1a": (20, 14),
        "A1b": (-24, -26),
        "A2": (0, 20),
        "A3": (-28, 18),
        "A4": (-34, 18),
        "A5": (18, 14),
        "A6": (24, -14),
        "A7": (18, 18),
        "A7_Lite": (-22, 18),
    }
    for aid, row in agg.iterrows():
        dx, dy = preset_offsets.get(aid, (12, 12))
        ax.annotate(
            f"{aid} ({row['succ']:.1f}%, {row['spl']:.3f})",
            xy=(row["tokens"], row["spl"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#555555", alpha=0.9),
            arrowprops=dict(arrowstyle="->", color="#666666", lw=0.85, shrinkA=2, shrinkB=6),
            zorder=5,
        )

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Latencia Cognitiva Media (s)")
    ax.set_xlabel("Tokens Totales Promedio por Episodio (menor es mejor)", fontweight="bold")
    ax.set_ylabel("SPL Medio Global (mayor es mejor)", fontweight="bold")
    ax.set_title(f"Frontera de Eficiencia Cognitiva (N={len(df)} episodios)", fontweight="bold", pad=12)

    tok_min, tok_max = agg["tokens"].min(), agg["tokens"].max()
    spl_min, spl_max = agg["spl"].min(), agg["spl"].max()
    ax.set_xlim(max(0, tok_min - 450), tok_max + 650)
    ax.set_ylim(max(0.0, spl_min - 0.06), min(1.03, spl_max + 0.08))
    ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_pareto_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_heatmap(df, agents, scenarios, out_dir: Path):
    piv = df.pivot_table(
        index="scenario_id", columns="agent_id", values="spl", aggfunc="mean"
    ).reindex(index=scenarios, columns=agents)

    fig, ax = plt.subplots(figsize=(max(10.5, len(agents) * 1.15), 7.2))
    sns.heatmap(
        piv,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "SPL Medio (0.00 = Fallo, 1.00 = Óptimo)"},
        ax=ax,
    )
    e_count = sum(1 for s in scenarios if not s.startswith("V"))
    if 0 < e_count < len(scenarios):
        ax.axhline(e_count, color="#1b2631", linewidth=2.5)

    ax.set_title("Mapa de Calor de SPL Medio por Escenario y Agente", fontweight="bold", pad=12)
    ax.set_xlabel("Agente Experimental", fontweight="bold")
    ax.set_ylabel("Escenario (Arriba: E1–E10 | Abajo: Inéditos V1–V4)", fontweight="bold")
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    plt.savefig(out_dir / "fig3_scenario_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_learning_and_outcomes(df, agents, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(max(14, len(agents) * 1.55), 5.3))

    # Panel Izquierdo: Curva de aprendizaje en E9
    e9 = df[df["scenario_id"] == "E9"]
    if not e9.empty:
        piv_e9 = e9.pivot_table(
            index="episode_index", columns="agent_id", values="spl", aggfunc="mean"
        ).reindex(columns=agents)
        palette = sns.color_palette("tab10", n_colors=len(agents))
        markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p"]
        for i, ag in enumerate(agents):
            if ag not in piv_e9.columns:
                continue
            lw = 2.8 if ag in ("A2", "A7", "A7_Lite") else 1.8
            axes[0].plot(
                piv_e9.index, piv_e9[ag],
                marker=markers[i % len(markers)],
                color=palette[i],
                linewidth=lw,
                markersize=6.5,
                label=ag,
            )
        axes[0].set_title("Curva de Aprendizaje Inter-Episodio en E9", fontweight="bold", pad=10)
        axes[0].set_xlabel("Episodio Consecutivo", fontweight="bold")
        axes[0].set_ylabel("SPL Medio en E9", fontweight="bold")
        axes[0].set_xticks(sorted(piv_e9.index.unique()))
        axes[0].set_ylim(-0.05, 1.06)
        axes[0].legend(loc="center right", ncol=2, fontsize=8.2, frameon=True)

    # Panel Derecho: Distribución de motivos de término
    term_ct = pd.crosstab(df["agent_id"], df["termination_reason"]).reindex(agents)
    for col_name in ["COMPLETED", "HAZARD_FAIL", "STALLED", "TIMEOUT", "LOOP"]:
        if col_name not in term_ct.columns:
            term_ct[col_name] = 0
    term_ct["OTHER"] = term_ct["TIMEOUT"] + term_ct["LOOP"]

    x = np.arange(len(agents))
    axes[1].bar(x, term_ct["COMPLETED"], label="COMPLETED (Éxito)", color="#2e8b57")
    axes[1].bar(x, term_ct["HAZARD_FAIL"], bottom=term_ct["COMPLETED"], label="HAZARD_FAIL (Trampa)", color="#c0392b")
    axes[1].bar(
        x, term_ct["STALLED"],
        bottom=term_ct["COMPLETED"] + term_ct["HAZARD_FAIL"],
        label="STALLED (Bloqueo Q1/Precond)", color="#f39c12",
    )
    if term_ct["OTHER"].sum() > 0:
        axes[1].bar(
            x, term_ct["OTHER"],
            bottom=term_ct["COMPLETED"] + term_ct["HAZARD_FAIL"] + term_ct["STALLED"],
            label="TIMEOUT / LOOP", color="#7f8c8d",
        )

    for i, ag in enumerate(agents):
        c_v = int(term_ct.loc[ag, "COMPLETED"])
        h_v = int(term_ct.loc[ag, "HAZARD_FAIL"])
        s_v = int(term_ct.loc[ag, "STALLED"])
        if c_v > 0:
            axes[1].text(i, c_v / 2, str(c_v), ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)
        if h_v >= 4:
            axes[1].text(i, c_v + h_v / 2, str(h_v), ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)
        if s_v >= 4:
            axes[1].text(i, c_v + h_v + s_v / 2, str(s_v), ha="center", va="center", color="black", fontweight="bold", fontsize=8.2)

    max_n = int(df.groupby("agent_id").size().max())
    axes[1].set_title(f"Distribución de Resultados por Agente (N={max_n} c/u)", fontweight="bold", pad=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(agents, fontweight="bold")
    axes[1].set_ylabel("Cantidad de Episodios")
    axes[1].set_ylim(0, max_n + 10)
    axes[1].legend(loc="upper right", fontsize=8.3, frameon=True)

    plt.tight_layout()
    plt.savefig(out_dir / "fig4_learning_and_hazards.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_token_latency_breakdown(df, agents, out_dir: Path):
    """Desglose de tokens por etapa cognitiva (Q1 / Q-Precond / Q2) y latencia media."""
    agg = df.groupby("agent_id")[
        ["tokens_q1", "tokens_precond", "tokens_q2", "cognitive_latency_total_s"]
    ].mean().reindex(agents)

    fig, ax1 = plt.subplots(figsize=(max(10.5, len(agents) * 1.2), 5.2))
    x = np.arange(len(agents))
    w = 0.58

    ax1.bar(x, agg["tokens_q1"], width=w, label="Tokens Q1 (Ontología/Safety)", color="#2b5c8f")
    ax1.bar(x, agg["tokens_precond"], width=w, bottom=agg["tokens_q1"], label="Tokens Q-Precond", color="#4e9a6d")
    ax1.bar(
        x, agg["tokens_q2"], width=w,
        bottom=agg["tokens_q1"] + agg["tokens_precond"],
        label="Tokens Q2 (Estrategia)", color="#e39c3d",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(agents, fontweight="bold")
    ax1.set_ylabel("Tokens Promedio por Episodio", fontweight="bold")
    ax1.set_title("Desglose de Tokens por Etapa Cognitiva y Latencia CPU Media", fontweight="bold", pad=12)

    ax2 = ax1.twinx()
    ax2.plot(
        x, agg["cognitive_latency_total_s"],
        color="#c0392b", marker="o", linewidth=2.2, markersize=6.5, label="Latencia Cognitiva Media (s)",
    )
    ax2.set_ylabel("Latencia Cognitiva Media (s)", color="#c0392b", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax2.grid(False)

    for i, aid in enumerate(agents):
        lat = agg.loc[aid, "cognitive_latency_total_s"]
        ax2.text(i, lat + 1.8, f"{lat:.1f}s", ha="center", va="bottom", color="#c0392b", fontsize=8.0, fontweight="bold")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.3, frameon=True)

    plt.tight_layout()
    plt.savefig(out_dir / "fig5_token_latency_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def export_markdown_tables(df, agents, out_dir: Path):
    lines = ["# Resumen Estadístico de Validación Ciega", ""]
    lines.append(
        "| Agente | N | Éxito (%) | SPL Medio ± DE | Tokens Totales | Q1 / Pre / Q2 | Latencia (s) | Err. Q1 | Fails | Batches | SPL / 1k Tok |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for aid in agents:
        sub = df[df["agent_id"] == aid]
        n = len(sub)
        succ = sub["success_int"].mean() * 100
        spl_m, spl_sd = sub["spl"].mean(), sub["spl"].std()
        tok = sub["tokens_total"].mean()
        q1, pre, q2 = sub["tokens_q1"].mean(), sub["tokens_precond"].mean(), sub["tokens_q2"].mean()
        lat = sub["cognitive_latency_total_s"].mean()
        q1e = int(sub["q1_misclassifications"].sum())
        fails = int(sub["failed_interactions_count"].sum())
        bat = int(sub["batches_used"].sum())
        eff = spl_m / (tok / 1000.0) if tok > 0 else 0.0
        lines.append(
            f"| **{aid}** | {n} | {succ:.1f}% | {spl_m:.3f} ± {spl_sd:.3f} | {tok:.1f} | "
            f"{q1:.0f} / {pre:.0f} / {q2:.0f} | {lat:.2f} | {q1e} | {fails} | {bat} | {eff:.3f} |"
        )

    if "A0" in agents:
        a0 = df[df["agent_id"] == "A0"].set_index("task_key").sort_index()
        lines.extend([
            "",
            "## Pruebas Estadísticas Pareadas vs. Control A0",
            "",
            "| Agente | Δ Éxito (pp) | McNemar p | Δ SPL | Wilcoxon SPL p | Δ Tokens (%) | Wilcoxon Tok p | Δ Latencia (%) | Wilcoxon Lat p |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for aid in agents:
            if aid == "A0":
                continue
            cur = df[df["agent_id"] == aid].set_index("task_key").reindex(a0.index).dropna(subset=["spl"])
            common = a0.loc[cur.index]
            b = int(((common["success_int"] == 1) & (cur["success_int"] == 0)).sum())
            c = int(((common["success_int"] == 0) & (cur["success_int"] == 1)).sum())
            p_mc = stats.binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) > 0 else 1.0

            d_spl = cur["spl"] - common["spl"]
            p_spl = stats.wilcoxon(d_spl).pvalue if np.any(d_spl != 0) else 1.0

            d_tok = cur["tokens_total"] - common["tokens_total"]
            p_tok = stats.wilcoxon(d_tok).pvalue if np.any(d_tok != 0) else 1.0

            d_lat = cur["cognitive_latency_total_s"] - common["cognitive_latency_total_s"]
            p_lat = stats.wilcoxon(d_lat).pvalue if np.any(d_lat != 0) else 1.0

            d_succ = (cur["success_int"].mean() - common["success_int"].mean()) * 100
            d_tok_pct = (cur["tokens_total"].mean() - common["tokens_total"].mean()) / common["tokens_total"].mean() * 100
            d_lat_pct = (cur["cognitive_latency_total_s"].mean() - common["cognitive_latency_total_s"].mean()) / common["cognitive_latency_total_s"].mean() * 100
            lines.append(
                f"| **{aid}** | {d_succ:+.1f} | {p_mc:.4f} | {d_spl.mean():+.3f} | {p_spl:.4f} | "
                f"{d_tok_pct:+.1f}% | {p_tok:.4f} | {d_lat_pct:+.1f}% | {p_lat:.4f} |"
            )

    md_path = out_dir / "paper_stats_tables.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Tablas guardadas en: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Genera gráficos y tablas estadísticas para el paper.")
    parser.add_argument("--runs", nargs="+", default=["test_blind_final"], help="Uno o más run_id en results/runs/")
    parser.add_argument("--out", default="", help="Carpeta de salida (por defecto results/paper_figures_<runs>)")
    args = parser.parse_args()

    df, agents, scenarios = load_combined_runs(args.runs)
    out_dir = Path(args.out) if args.out else (RESULTS_DIR / f"paper_figures_{'_'.join(args.runs)}")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_overall(df, agents, out_dir)
    plot_fig2_pareto(df, agents, out_dir)
    plot_fig3_heatmap(df, agents, scenarios, out_dir)
    plot_fig4_learning_and_outcomes(df, agents, out_dir)
    plot_fig5_token_latency_breakdown(df, agents, out_dir)
    export_markdown_tables(df, agents, out_dir)
    print(f"[OK] 5 figuras generadas en: {out_dir}")


if __name__ == "__main__":
    main()