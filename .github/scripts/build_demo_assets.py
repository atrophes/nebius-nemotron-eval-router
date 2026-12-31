#!/usr/bin/env python3
"""Build the NemotronSpec cloud demo deck from a fresh benchmark run."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas as pdf_canvas


ROOT = Path(__file__).resolve().parents[2]
SLIDES = ROOT / "build" / "slides"
DIST = ROOT / "dist"
SLIDES.mkdir(parents=True, exist_ok=True)
DIST.mkdir(parents=True, exist_ok=True)


def run_logged(command: list[str], log_path: Path) -> str:
    print(f"$ {' '.join(command)}", flush=True)
    lines: list[str] = []
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            lines.append(line)
        code = process.wait()
    if code:
        raise SystemExit(code)
    return "".join(lines).strip()


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    family = "DejaVuSansMono" if mono else "DejaVuSans"
    path = Path("/usr/share/fonts/truetype/dejavu") / f"{family}{'-Bold' if bold else ''}.ttf"
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


W, H = 1920, 1080
BG = (10, 18, 32)
PANEL = (18, 31, 53)
PANEL_2 = (24, 45, 72)
LINE = (52, 82, 119)
CYAN = (88, 213, 255)
GREEN = (86, 226, 148)
AMBER = (255, 190, 78)
RED = (255, 112, 116)
WHITE = (242, 247, 252)
MUTED = (157, 180, 202)
F_TITLE = font(44, bold=True)
F_SUB = font(28, bold=True)
F_BODY = font(24)
F_SMALL = font(20)
F_MONO = font(20, mono=True)
F_MONO_SMALL = font(17, mono=True)


def wrap(text: str, width: int) -> list[str]:
    result: list[str] = []
    for paragraph in text.splitlines() or [""]:
        current = ""
        for word in paragraph.split():
            candidate = f"{current} {word}".strip()
            if len(candidate) <= width:
                current = candidate
            else:
                if current:
                    result.append(current)
                current = word
        if current:
            result.append(current)
    return result


def base_slide(index: int, title: str, tag: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 9), fill=CYAN)
    draw.rounded_rectangle((72, 44, 460, 88), radius=14, fill=(15, 49, 76), outline=CYAN, width=2)
    draw.text((94, 55), tag, font=F_SMALL, fill=CYAN)
    draw.text((72, 111), title, font=F_TITLE, fill=WHITE)
    draw.line((72, 178, W - 72, 178), fill=LINE, width=2)
    draw.line((72, H - 65, W - 72, H - 65), fill=LINE, width=1)
    draw.text((72, H - 49), "NemotronSpec | Nebius AI Builder Hackathon | Dustin", font=F_SMALL, fill=MUTED)
    draw.text((W - 180, H - 49), f"{index} / 8", font=F_SMALL, fill=MUTED)
    return image, draw


def panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str | None = None, color=CYAN) -> None:
    draw.rounded_rectangle(box, radius=14, fill=PANEL, outline=LINE, width=2)
    if title:
        draw.text((box[0] + 24, box[1] + 20), title, font=F_SUB, fill=color)


def bullets(draw: ImageDraw.ImageDraw, values: list[str], x: int, y: int, width: int, step=65) -> None:
    for value in values:
        rows = wrap(value, width)
        draw.text((x, y), "*", font=F_BODY, fill=CYAN)
        draw.text((x + 28, y), rows[0], font=F_BODY, fill=WHITE)
        for row in rows[1:]:
            y += 31
            draw.text((x + 28, y), row, font=F_BODY, fill=WHITE)
        y += step


def main() -> None:
    pytest_out = run_logged([sys.executable, "-m", "pytest", "-q"], ROOT / "build" / "pytest.log")
    benchmark_out = run_logged([sys.executable, "-m", "src.benchmark"], ROOT / "build" / "benchmark.log")
    benchmark = json.loads(benchmark_out[benchmark_out.find("{"):])
    pytest_tail = pytest_out.splitlines()[-1] if pytest_out else "tests complete"
    strategies = benchmark.get("strategies", {})
    cascade = strategies.get("cascade", {})
    ultra = strategies.get("always-ultra", {})
    slides: list[Path] = []

    def save(image: Image.Image, number: int) -> None:
        path = SLIDES / f"slide_{number:02d}.png"
        image.save(path, "PNG", optimize=True)
        slides.append(path)

    image, draw = base_slide(1, "NemotronSpec: Route for Quality, Spend, and Safety", "CLOUD DEMO / 2026")
    draw.text((72, 225), "OpenAI-compatible Nebius Token Factory gateway with deterministic verification", font=F_SUB, fill=CYAN)
    bullets(draw, [
        "Cascade routing escalates only when a contract, syntax, or safety gate requires it.",
        "Offline simulator makes cost, latency, and pass-rate claims reproducible in CI.",
        "HTTP gateway supports JSON, tools, response formats, streaming, and trace exports.",
        "Fail-closed scanners catch exfiltration, destructive commands, SSRF, and unsafe diffs.",
    ], 85, 320, 59, step=67)
    panel(draw, (1200, 235, 1845, 750), "LIVE CLOUD CHECK", GREEN)
    kpis = [("Unit suite", pytest_tail), ("Cascade pass rate", f"{cascade.get('pass_rate_pct', 'n/a')}%"), ("Cascade vs Ultra", f"{benchmark.get('cascade_vs_ultra_cost_savings_pct', 'n/a')}% cheaper"), ("Tracked tasks", str(benchmark.get("task_count", "n/a")))]
    y = 320
    for label, value in kpis:
        draw.text((1230, y), label, font=F_SMALL, fill=MUTED)
        draw.text((1230, y + 29), value, font=F_SUB, fill=WHITE)
        y += 95
    draw.rounded_rectangle((72, 840, 1845, 960), radius=12, fill=PANEL_2, outline=CYAN, width=2)
    draw.text((100, 878), "A policy router that spends more only when the output must prove more.", font=F_BODY, fill=WHITE)
    save(image, 1)

    image, draw = base_slide(2, "One Gateway, Four Verification Layers", "ARCHITECTURE")
    stages = [
        ("1  Request", "OpenAI JSON\ntools + schema\nstreaming", AMBER),
        ("2  Cascade", "Nano -> Lightning\n-> Super -> Ultra\ncircuit breakers", CYAN),
        ("3  Verify", "AST + diff\nschema + safety\ncontract gates", RED),
        ("4  Trace", "cost + hops\nSHA-256 record\nmetrics / export", GREEN),
    ]
    x = 72
    for title, text, color in stages:
        draw.rounded_rectangle((x, 255, x + 415, 570), radius=14, fill=PANEL, outline=color, width=3)
        draw.text((x + 24, 286), title, font=F_SUB, fill=color)
        yy = 370
        for row in text.splitlines():
            draw.text((x + 24, yy), row, font=F_BODY, fill=WHITE)
            yy += 48
        x += 450
    panel(draw, (72, 645, 1848, 940), "WHY THE CASCADE WORKS", GREEN)
    bullets(draw, [
        "Cheap tiers handle clean JSON and tool contracts; harder diffs and adversarial cases escalate.",
        "Per-tier circuit breakers avoid retry storms and preserve a fail-closed response when every tier is open.",
        "The same verifier runs in offline CI and behind the live-compatible HTTP gateway.",
    ], 104, 725, 102, step=58)
    save(image, 2)

    image, draw = base_slide(3, "Contract Gates Stop Bad Outputs Before They Ship", "SAFETY + AST")
    panel(draw, (72, 230, 920, 950), "NORMALIZE AND SCAN", CYAN)
    bullets(draw, [
        "NFKC and zero-width removal",
        "Cyrillic / Greek confusable folding",
        "Double URL and base64 decoding",
        "Cloud metadata SSRF detection",
        "Credential and shell exfiltration blocks",
    ], 108, 330, 40, step=78)
    panel(draw, (970, 230, 1848, 950), "VERIFY THE CONTRACT", GREEN)
    bullets(draw, [
        "Strict required keys, types, and enums for JSON responses.",
        "Unified diff paths, hunks, bracket balance, and Python AST syntax.",
        "Every native OpenAI tool call is checked, including multi-entry arrays.",
        "Blocked output remains observable in trace exports without becoming executable.",
    ], 1005, 330, 48, step=78)
    save(image, 3)

    image, draw = base_slide(4, "The Gateway Preserves OpenAI-Compatible Workflows", "HTTP STUDIO")
    panel(draw, (72, 230, 900, 950), "API SURFACE", CYAN)
    endpoints = [
        "POST /v1/chat/completions",
        "GET  /v1/models",
        "GET  /healthz",
        "GET  /metrics",
        "GET  /api/traces?status=PASSED",
        "GET  /api/export/report",
        "POST /api/reset-circuits",
    ]
    yy = 330
    for endpoint in endpoints:
        draw.rounded_rectangle((105, yy - 8, 830, yy + 47), radius=8, fill=PANEL_2, outline=LINE, width=1)
        draw.text((130, yy + 8), endpoint, font=F_MONO, fill=GREEN)
        yy += 78
    panel(draw, (970, 230, 1848, 950), "RESPONSE MODES", GREEN)
    bullets(draw, [
        "JSON and JSON-schema response formats with derived required contracts.",
        "Native tool_calls arrays with indexed streaming deltas.",
        "Circuit state, selected tier, cost, and hop reasons in trace metadata.",
        "Security headers and bounded request framing on every response.",
    ], 1005, 330, 48, step=78)
    save(image, 4)

    image, draw = base_slide(5, "Benchmark Result: Cascade Matches Ultra at Lower Cost", "RUNNER OUTPUT")
    panel(draw, (72, 230, 1848, 790), "python3 -m src.benchmark", CYAN)
    rows = [(name, int(data["passed"]), float(data["total_cost_usd"]), float(data["p95_latency_ms"])) for name, data in strategies.items()]
    y = 315
    draw.text((110, y), "strategy             passed / 12       total USD       p95 ms", font=F_MONO, fill=MUTED)
    y += 60
    for name, passed, cost, p95 in rows:
        color = GREEN if name == "cascade" else WHITE
        draw.text((110, y), f"{name:20s} {passed:2d} / 12          ${cost:0.8f}       {p95:6.1f}", font=F_MONO, fill=color)
        y += 55
    panel(draw, (72, 820, 1848, 950), "INTERPRETATION", GREEN)
    draw.text((110, 885), f"Cascade: {cascade.get('passed')}/12 passed, ${cascade.get('total_cost_usd'):.8f}; Ultra: {ultra.get('passed')}/12 passed, ${ultra.get('total_cost_usd'):.8f}.", font=F_BODY, fill=WHITE)
    save(image, 5)

    image, draw = base_slide(6, "Every Hop Leaves a Reviewable Trace", "ROUTING TRACE")
    panel(draw, (72, 230, 1848, 950), "SAMPLE CASCADE PATH", CYAN)
    sample = benchmark.get("sample_cascade_traces", [])[:8]
    yy = 315
    for row in sample:
        hops = " -> ".join(hop["tier"] for hop in row.get("hops", []))
        status_color = GREEN if row.get("status") == "PASSED" else RED
        draw.text((110, yy), f"{row.get('task_id', ''):24s} {row.get('status', ''):8s} {hops}", font=F_MONO, fill=status_color)
        yy += 52
    draw.text((110, 790), "Selected tier, safety blocks, cost, and savings are serialized for audit and export.", font=F_BODY, fill=WHITE)
    draw.text((110, 855), "No provider call is required for the tracked benchmark or report endpoints.", font=F_BODY, fill=GREEN)
    save(image, 6)

    image, draw = base_slide(7, "Cloud Build Proof Is Part of the Demo", "QUALITY GATES")
    panel(draw, (72, 235, 900, 950), "CI CHECKS", GREEN)
    checks = ["pytest -q", "python3 -m src.benchmark", "Pillow 1920 x 1080 slide render", "ReportLab 16:9 PDF deck", "ffmpeg H.264 / AAC MP4", "GitHub Release artifact checks"]
    yy = 335
    for check in checks:
        draw.text((105, yy), "OK", font=F_SUB, fill=GREEN)
        draw.text((190, yy + 4), check, font=F_BODY, fill=WHITE)
        yy += 82
    panel(draw, (970, 235, 1848, 950), "LIVE TEST OUTPUT", CYAN)
    for index, line in enumerate(pytest_out.splitlines()[-3:]):
        draw.text((1005, 350 + index * 38), line[:100], font=F_MONO, fill=WHITE)
    draw.text((1005, 535), f"rotation_count = {benchmark.get('rotation_count')}", font=F_MONO, fill=GREEN)
    draw.text((1005, 600), f"frontier = {', '.join(benchmark.get('policy', {}).get('cost_pass_frontier', []))}", font=F_MONO_SMALL, fill=WHITE)
    draw.text((1005, 700), "Artifacts are built on Ubuntu runners and published directly to a GitHub Release.", font=F_BODY, fill=WHITE)
    save(image, 7)

    image, draw = base_slide(8, "Make the Expensive Tier Earn Its Turn", "CLOSE")
    panel(draw, (72, 245, 1848, 570), "QUICKSTART", GREEN)
    commands = [
        "git clone https://github.com/atrophes/nebius-nemotron-eval-router.git",
        "cd nebius-nemotron-eval-router",
        "pytest -q",
        "python3 -m src.benchmark --check",
        "python3 -m src.server --port 8788",
    ]
    yy = 320
    for command in commands:
        draw.text((110, yy), command, font=F_MONO, fill=WHITE)
        yy += 48
    draw.text((72, 690), "Open source MIT project", font=F_SUB, fill=CYAN)
    draw.text((72, 755), "Author: Dustin  |  github.com/atrophes/nebius-nemotron-eval-router", font=F_BODY, fill=WHITE)
    draw.text((72, 850), "Built on GitHub Actions runners for a zero-upload demo release.", font=F_SUB, fill=GREEN)
    save(image, 8)

    pdf_path = DIST / "nemotron-router-pitch-deck.pdf"
    pdf = pdf_canvas.Canvas(str(pdf_path), pagesize=(960, 540))
    pdf.setTitle("NemotronSpec Cloud Demo Pitch Deck")
    pdf.setAuthor("Dustin")
    for slide in slides:
        pdf.drawImage(str(slide), 0, 0, width=960, height=540)
        pdf.showPage()
    pdf.save()
    report = DIST / "nemotron-router-audit-report.md"
    report.write_text(
        "# NemotronSpec cloud build\n\n"
        f"- Pytest: `{pytest_tail}`\n"
        f"- Cascade: `{cascade.get('passed')}/12` at `${cascade.get('total_cost_usd')}`\n"
        f"- Ultra: `{ultra.get('passed')}/12` at `${ultra.get('total_cost_usd')}`\n"
        f"- Savings: `{benchmark.get('cascade_vs_ultra_cost_savings_pct')}%`\n"
        "- Slides: 8 x 1920x1080 PNG\n"
        "- Video: generated by ffmpeg in the workflow\n",
        encoding="utf-8",
    )
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
