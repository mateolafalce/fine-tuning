import json
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODES = {"cot": "With reasoning", "no_cot": "Without reasoning"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TRAINED, UNTRAINED = "#257de0", "#a0a0a0"
LOSS_COLORS = ("#257de0", "#f47230")
WIDTH = 1200

ORIGINAL = ("original", "Original", False)
BRIEF = ("brief", "Prompt: “Answer briefly.”", False)
CAVEMAN = ("caveman", "Prompt: caveman rules", False)
LORA = ("trained: lora-lr0.0002-n1319", "SFT, LoRA", True)
FULL = ("trained: full-lr1e-05-n1319", "SFT, full", True)
DPO_LOW = ("trained: dpo-lr1e-05-n1319", "DPO, 1e-5", True)
DPO_HIGH = ("trained: dpo-lr5e-05-n1319", "DPO, 5e-5", True)
ADAPTER = (LORA[0], "This adapter", True)


def read_results(path):
    results = {}
    for section in re.split(r"^## ", path.read_text(), flags=re.M)[1:]:
        mode = section.split("\n", 1)[0].strip()
        for line in section.splitlines():
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            interval = re.match(r"([\d.]+)% \[([\d.]+), ([\d.]+)\]", cells[6]) if len(cells) > 6 else None
            if interval:
                accuracy, low, high = map(float, interval.groups())
                results[mode, cells[0]] = {"tokens": int(cells[4]), "accuracy": accuracy, "low": low, "high": high}
    return results


def text(x, y, value, size=17, color=INK, weight=400, anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(value)}</text>'


def line(x1, y1, x2, y2, color, width=1, dash=None):
    dashes = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{dashes}/>'


def dot(x, y, color, radius=7):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color}" stroke="#ffffff" stroke-width="2"/>'


def document(height, title, subtitle, body):
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" font-family="Inter,Helvetica,Arial,sans-serif">',
        f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
        text(40, 48, title, 26, weight=600),
        text(40, 78, subtitle, color=MUTED),
    ]
    return "\n".join([*head, *body, "</svg>"]) + "\n"


def comparison_chart(results, models, title, subtitle):
    def bar_x(tokens):
        return 320 + tokens / 2400 * 380

    def accuracy_x(value):
        return 770 + (value - 50) / 50 * 310

    body = [text(320, 124, "Mean output tokens per question", weight=600), text(770, 124, "Accuracy, with 95% interval", weight=600)]
    if any(trained for _, _, trained in models) and not all(trained for _, _, trained in models):
        for x, label, color in ((900, "Not trained", UNTRAINED), (1040, "Trained", TRAINED)):
            body += [f'<rect x="{x}" y="35" width="14" height="14" rx="3" fill="{color}"/>', text(x + 22, 48, label, 16, MUTED)]
    y = 150
    for mode, mode_name in MODES.items():
        body.append(text(40, y + 22, mode_name, 18, weight=600))
        top, bottom = y + 36, y + 36 + 46 * len(models)
        body += [line(accuracy_x(tick), top, accuracy_x(tick), bottom, GRID) for tick in range(50, 101, 10)]
        original = accuracy_x(results[mode, "original"]["accuracy"])
        body += [line(original, top, original, bottom, MUTED, 1.5, "6 4"), line(320, top, 320, bottom, "#c8c8c8")]
        for index, (key, label, trained) in enumerate(models):
            row, center, color = results[mode, key], top + 23 + 46 * index, TRAINED if trained else UNTRAINED
            weight, end = 600 if trained else 400, bar_x(row["tokens"])
            body += [
                text(40, center + 6, label, 18, weight=weight),
                f'<path d="M320,{center - 11}H{end - 4:.1f}a4,4 0 0 1 4,4V{center + 7}a4,4 0 0 1 -4,4H320Z" fill="{color}"/>',
                text(end + 10, center + 6, f"{row['tokens']:,}", 18, weight=weight),
                line(accuracy_x(row["low"]), center, accuracy_x(row["high"]), center, color, 2),
                dot(accuracy_x(row["accuracy"]), center, color, 6),
                text(1160, center + 6, f"{row['accuracy']}%", 18, weight=weight, anchor="end"),
            ]
        y = bottom + 14
    body += [text(accuracy_x(tick), y + 10, f"{tick}%", 15, MUTED, anchor="middle") for tick in range(50, 101, 10)]
    body.append(text(40, y + 44, "Dashed line: accuracy of the original model in the same mode.", 15, MUTED))
    return document(y + 66, title, subtitle, body)


def loss_chart(panels, title, subtitle):
    body = []

    def loss_y(value):
        return 380 - value / 0.5 * 230

    for left, (name, runs) in zip((90, 670), panels):
        def epoch_x(epoch):
            return left + epoch * 125

        body.append(text(left, 124, name, weight=600))
        for tick in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
            body += [line(left, loss_y(tick), left + 375, loss_y(tick), GRID), text(left - 12, loss_y(tick) + 5, f"{tick:.1f}", 15, MUTED, anchor="end")]
        body += [text(epoch_x(epoch), 408, "Before" if epoch == 0 else f"Epoch {epoch}", 15, MUTED, anchor="middle") for epoch in range(4)]
        ends = [loss_y(losses[-1]) for _, losses in runs]
        middle, half = sum(ends) / 2, max(abs(ends[0] - ends[1]), 22) / 2
        for (label, losses), color, label_y in zip(runs, LOSS_COLORS, (middle + half, middle - half)):
            points = " ".join(f"{epoch_x(epoch):.1f},{loss_y(loss):.1f}" for epoch, loss in enumerate(losses))
            best = min(range(len(losses)), key=losses.__getitem__)
            body += [
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>',
                dot(epoch_x(best), loss_y(losses[best]), color),
                text(left + 387, label_y + 6, label, 17),
            ]
    body.append(text(40, 448, "Dot: the epoch each run keeps, the one with the lowest loss.", 15, MUTED))
    return document(470, title, subtitle, body)


def validation_losses(run):
    manifest = json.loads((RESULTS / "sft" / run / "training_manifest.json").read_text())
    return [entry["validation_loss"] for entry in manifest["history"]]


def figures():
    results = read_results(RESULTS / "dpo/comparison.md")
    subtitle = "Qwen3-1.7B on the 1,319 questions of GSM8K test"
    loss_panels = [
        ("LoRA", [("2e-4", validation_losses("lora-lr0.0002")), ("6e-4", validation_losses("lora-lr0.0006"))]),
        ("Full fine-tuning", [("1e-5", validation_losses("full-lr1e-05")), ("3e-5", validation_losses("full-lr3e-05"))]),
    ]
    return {
        FIGURES / "baseline.svg": comparison_chart(results, [ORIGINAL, BRIEF, CAVEMAN], "A prompt cuts 72% of the tokens, and is only safe with reasoning", subtitle),
        FIGURES / "sft_loss.svg": loss_chart(loss_panels, "Validation loss stops improving after one or two epochs", "Validation loss of SFT on 137 held-out replies, by learning rate"),
        FIGURES / "sft.svg": comparison_chart(results, [ORIGINAL, CAVEMAN, LORA, FULL], "SFT matches the caveman prompt without needing it", subtitle),
        FIGURES / "dpo.svg": comparison_chart(results, [ORIGINAL, LORA, DPO_LOW, DPO_HIGH], "DPO writes even less, and starts to lose accuracy", subtitle),
        ROOT / "hub/results.svg": comparison_chart(results, [ORIGINAL, BRIEF, CAVEMAN, ADAPTER], "With reasoning: 73% fewer tokens, similar accuracy", subtitle),
    }


def main():
    FIGURES.mkdir(exist_ok=True)
    for path, content in figures().items():
        path.write_text(content)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
