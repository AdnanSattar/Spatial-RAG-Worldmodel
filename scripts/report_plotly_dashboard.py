#!/usr/bin/env python3
"""
Plotly Interactive Dashboard for Spatial-RAG World Model

Generates an interactive HTML dashboard with experiment results.

Usage:
    python scripts/report_plotly_dashboard.py

Output:
    reports/experiment_dashboard.html
"""

import csv
import os
from datetime import datetime

try:
    import pandas as pd
    import plotly.graph_objs as go
    from plotly.subplots import make_subplots

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


CSV_PATH = "logs/experiment_results.csv"
OUT_DIR = "reports"
OUT_HTML = os.path.join(OUT_DIR, "experiment_dashboard.html")


def load_df(csv_path: str):
    """Load experiment results as DataFrame."""
    return pd.read_csv(csv_path)


def make_dashboard(df: pd.DataFrame):
    """Generate interactive Plotly dashboard."""
    os.makedirs(OUT_DIR, exist_ok=True)

    # Create subplot figure
    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            "Latent MSE Over Training",
            "Improvement Per Epoch",
            "Baseline vs Retrieval Scatter",
            "Cumulative Improvement",
            "MSE Distributions",
            "Relative Improvement (%)",
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.1,
    )

    epochs = df["epoch"].tolist()
    baseline = df["baseline_mse"].tolist()
    retrieval = df["retrieval_mse"].tolist()
    improvement = df["improvement"].tolist()

    # Plot 1: Learning curves
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=baseline,
            mode="lines+markers",
            name="Baseline",
            line=dict(color="#3498db", width=2),
            marker=dict(size=8),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=retrieval,
            mode="lines+markers",
            name="Retrieval",
            line=dict(color="#2ecc71", width=2),
            marker=dict(size=8),
        ),
        row=1,
        col=1,
    )

    # Plot 2: Improvement bars
    colors = ["#27ae60" if x > 0 else "#e74c3c" for x in improvement]
    fig.add_trace(
        go.Bar(
            x=epochs,
            y=improvement,
            name="Improvement",
            marker_color=colors,
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=0, line_dash="dash", row=1, col=2)

    # Plot 3: Scatter comparison
    fig.add_trace(
        go.Scatter(
            x=baseline,
            y=retrieval,
            mode="markers",
            name="Epoch",
            marker=dict(
                size=12,
                color=epochs,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Epoch", x=0.45),
            ),
            text=[f"Epoch {e}" for e in epochs],
            hovertemplate="Baseline: %{x:.4f}<br>Retrieval: %{y:.4f}<br>%{text}",
        ),
        row=2,
        col=1,
    )
    # Add diagonal line
    max_val = max(max(baseline), max(retrieval))
    min_val = min(min(baseline), min(retrieval))
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            line=dict(dash="dash", color="gray"),
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Plot 4: Cumulative improvement
    cumulative = [sum(improvement[: i + 1]) for i in range(len(improvement))]
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=cumulative,
            mode="lines+markers",
            fill="tozeroy",
            name="Cumulative",
            line=dict(color="#27ae60", width=2),
            fillcolor="rgba(39, 174, 96, 0.3)",
        ),
        row=2,
        col=2,
    )

    # Plot 5: Box plots
    fig.add_trace(
        go.Box(y=baseline, name="Baseline", marker_color="#3498db"), row=3, col=1
    )
    fig.add_trace(
        go.Box(y=retrieval, name="Retrieval", marker_color="#2ecc71"), row=3, col=1
    )

    # Plot 6: Relative improvement %
    relative_imp = [
        (b - r) / b * 100 if b > 0 else 0 for b, r in zip(baseline, retrieval)
    ]
    fig.add_trace(
        go.Bar(
            x=epochs,
            y=relative_imp,
            name="Relative %",
            marker_color=["#27ae60" if x > 0 else "#e74c3c" for x in relative_imp],
            showlegend=False,
        ),
        row=3,
        col=2,
    )

    # Update layout
    fig.update_layout(
        title=dict(
            text="Spatial-RAG World Model: Experiment Dashboard",
            font=dict(size=24),
            x=0.5,
        ),
        template="plotly_white",
        height=900,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )

    # Axis labels
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_yaxes(title_text="Latent MSE", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="MSE Improvement", row=1, col=2)
    fig.update_xaxes(title_text="Baseline MSE", row=2, col=1)
    fig.update_yaxes(title_text="Retrieval MSE", row=2, col=1)
    fig.update_xaxes(title_text="Epoch", row=2, col=2)
    fig.update_yaxes(title_text="Cumulative Improvement", row=2, col=2)
    fig.update_xaxes(title_text="Model", row=3, col=1)
    fig.update_yaxes(title_text="MSE", row=3, col=1)
    fig.update_xaxes(title_text="Epoch", row=3, col=2)
    fig.update_yaxes(title_text="Improvement (%)", row=3, col=2)

    # Generate HTML
    html_content = generate_full_html(fig, df)

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Dashboard saved: {OUT_HTML}")


def generate_full_html(fig, df: pd.DataFrame) -> str:
    """Generate complete HTML with embedded data and download button."""

    # Get Plotly HTML
    plotly_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

    # Encode CSV for download
    csv_data = df.to_csv(index=False)

    # Calculate summary stats
    final_baseline = df["baseline_mse"].iloc[-1]
    final_retrieval = df["retrieval_mse"].iloc[-1]
    final_improvement = final_baseline - final_retrieval
    avg_improvement = df["improvement"].mean()

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Spatial-RAG World Model Dashboard</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #eee;
            min-height: 100vh;
        }}
        .header {{
            background: rgba(255,255,255,0.05);
            padding: 20px 40px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        .header h1 {{
            font-size: 28px;
            font-weight: 600;
            color: #fff;
        }}
        .header p {{
            color: #888;
            margin-top: 5px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .stat-card {{
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            padding: 20px;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .stat-card h3 {{
            font-size: 14px;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .stat-card .value {{
            font-size: 32px;
            font-weight: 600;
            color: #2ecc71;
            margin-top: 10px;
        }}
        .stat-card.baseline .value {{ color: #3498db; }}
        .stat-card.retrieval .value {{ color: #2ecc71; }}
        .stat-card.improvement .value {{ color: #f39c12; }}
        .chart-container {{
            background: rgba(255,255,255,0.02);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
        }}
        .actions {{
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
        }}
        .btn {{
            background: #2ecc71;
            color: #fff;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 600;
            transition: all 0.2s;
        }}
        .btn:hover {{
            background: #27ae60;
            transform: translateY(-2px);
        }}
        .btn-secondary {{
            background: rgba(255,255,255,0.1);
        }}
        .btn-secondary:hover {{
            background: rgba(255,255,255,0.2);
        }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🌍 Spatial-RAG World Model Dashboard</h1>
        <p>Experiment Results: Baseline vs Retrieval-Conditioned Transition</p>
    </div>
    
    <div class="container">
        <div class="stats-grid">
            <div class="stat-card baseline">
                <h3>Final Baseline MSE</h3>
                <div class="value">{final_baseline:.4f}</div>
            </div>
            <div class="stat-card retrieval">
                <h3>Final Retrieval MSE</h3>
                <div class="value">{final_retrieval:.4f}</div>
            </div>
            <div class="stat-card improvement">
                <h3>Final Improvement</h3>
                <div class="value">{final_improvement:.4f}</div>
            </div>
            <div class="stat-card">
                <h3>Avg Improvement</h3>
                <div class="value" style="color: #9b59b6;">{avg_improvement:.4f}</div>
            </div>
        </div>
        
        <div class="actions">
            <button class="btn" onclick="downloadCSV()">📥 Download CSV</button>
            <button class="btn btn-secondary" onclick="window.print()">🖨️ Print Report</button>
        </div>
        
        <div class="chart-container">
            {plotly_html}
        </div>
    </div>
    
    <div class="footer">
        Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | Spatial-RAG World Model
    </div>
    
    <script>
        const csvData = `{csv_data}`;
        
        function downloadCSV() {{
            const blob = new Blob([csvData], {{type: 'text/csv;charset=utf-8;'}});
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'experiment_results.csv';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        }}
    </script>
</body>
</html>
"""
    return html


def main():
    """Main entry point."""
    if not PLOTLY_AVAILABLE:
        print("Error: plotly and pandas are required.")
        print("Install with: pip install plotly pandas")
        return

    if not os.path.exists(CSV_PATH):
        print(f"Results not found: {CSV_PATH}")
        print("Run the experiment first:")
        print("  python scripts/experiment_retrieval_vs_baseline.py")
        return

    df = load_df(CSV_PATH)
    make_dashboard(df)


if __name__ == "__main__":
    main()
