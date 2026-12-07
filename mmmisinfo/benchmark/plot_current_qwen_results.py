"""Draw a grouped bar chart from the current exported Qwen metrics."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results/serper_skill_scaling/analysis/current_slide_results_2026-11-04/metrics.json"
OUT = ROOT / "results/serper_skill_scaling/analysis/plots/current_qwen_skill_comparison.png"
FONT = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
BOLD = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = BOLD if bold and BOLD.exists() else FONT
    return ImageFont.truetype(str(path), size)


def main() -> None:
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    models = [("Qwen3.5 9B", "qwen3.5:9b"), ("Qwen3-VL 32B", "qwen3-vl:32b")]
    conditions = [("baseline", "Baseline", "#36566f"),
                  ("unified", "Unified", "#168b8e"),
                  ("routed", "Routed", "#e58a2b")]
    tasks = [("binary", "Binary accuracy"), ("four_way", "Four-way accuracy")]

    width, height = 1920, 900
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    navy, gray, grid = "#17324d", "#52697b", "#dce4e9"
    panel_width = 790
    panels = [(180, tasks[0]), (1000, tasks[1])]
    chart_top, chart_bottom = 160, 690
    bar_width, gap = 82, 18
    for panel_x, (task, title) in panels:
        draw.text((panel_x + panel_width // 2, 130), title,
                  fill=navy, font=font(27, True), anchor="mm")
        for tick in range(0, 101, 20):
            y = chart_bottom - (chart_bottom - chart_top) * tick / 100
            draw.line((panel_x + 54, y, panel_x + panel_width, y), fill=grid, width=2)
            draw.text((panel_x + 42, y), str(tick), fill=gray,
                      font=font(20), anchor="rm")
        group_centers = [panel_x + 270, panel_x + 625]
        for model_index, (model_name, model_key) in enumerate(models):
            center = group_centers[model_index]
            first_x = center - (3 * bar_width + 2 * gap) / 2
            for cond_index, (condition, label, color) in enumerate(conditions):
                value = data["models"][model_key]["conditions"][condition]["metrics"][task]["accuracy"] * 100
                x0 = first_x + cond_index * (bar_width + gap)
                y0 = chart_bottom - (chart_bottom - chart_top) * value / 100
                draw.rounded_rectangle((x0, y0, x0 + bar_width, chart_bottom),
                                       radius=9, fill=color)
                draw.text((x0 + bar_width / 2, y0 - 18), f"{value:.1f}%",
                          fill=navy, font=font(20, True), anchor="ms")
            draw.text((center, chart_bottom + 42), model_name,
                      fill=navy, font=font(23, True), anchor="mm")

    legend_y = 815
    legend_width = 250
    legend_x = (width - legend_width * 3) // 2
    for i, (_, label, color) in enumerate(conditions):
        x = legend_x + i * legend_width
        draw.rounded_rectangle((x, legend_y, x + 26, legend_y + 24),
                               radius=4, fill=color)
        draw.text((x + 38, legend_y + 12), label, fill=gray,
                  font=font(22), anchor="lm")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, optimize=True)
    print(OUT)


if __name__ == "__main__":
    main()
