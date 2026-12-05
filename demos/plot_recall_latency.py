#!/usr/bin/env python3
"""Plot recall vs latency from two-hop PLOT lines into a standalone SVG.

Reads lines of the form:
    PLOT,<tag>,<method>,<ef>,<recall>,<latency_ms>
and writes one SVG per <tag> with one curve per method (points labelled by ef).
No third-party dependencies.
"""
import sys
import math
from collections import defaultdict

W, H = 760, 540
ML, MR, MT, MB = 78, 170, 44, 66          # margins
PW, PH = W - ML - MR, H - MT - MB         # plot area
COLORS = {"one-hop": "#d62728", "two-hop": "#1f77b4"}


def parse(path):
    series = defaultdict(lambda: defaultdict(list))  # tag -> method -> [(ef,rec,lat)]
    for ln in open(path):
        if not ln.startswith("PLOT,"):
            continue
        _, tag, method, ef, rec, lat = ln.strip().split(",")
        series[tag][method].append((int(ef), float(rec), float(lat)))
    for tag in series:
        for m in series[tag]:
            series[tag][m].sort()
    return series


def nice_bounds(lo, hi):
    if hi <= lo:
        hi = lo + 1
    span = hi - lo
    step = 10 ** math.floor(math.log10(span))
    for s in (step, step * 2, step * 5, step * 10):
        if span / s <= 6:
            step = s
            break
    return math.floor(lo / step) * step, math.ceil(hi / step) * step, step


def svg_plot(tag, methods):
    lats = [p[2] for m in methods.values() for p in m]
    recs = [p[1] for m in methods.values() for p in m]
    xlo, xhi, xs = nice_bounds(min(lats), max(lats))
    ylo, yhi, ys = nice_bounds(min(recs), max(recs))
    ylo = max(0.0, ylo)
    yhi = min(1.0001, yhi)

    def X(v):
        return ML + (v - xlo) / (xhi - xlo) * PW

    def Y(v):
        return MT + (1 - (v - ylo) / (yhi - ylo)) * PH

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'font-family="Helvetica,Arial,sans-serif" font-size="13">']
    s.append(f'<rect width="{W}" height="{H}" fill="white"/>')
    s.append(f'<text x="{ML}" y="24" font-size="16" font-weight="bold">'
             f'Filtered search: recall@10 vs latency &#8212; {tag}</text>')

    # gridlines + axis ticks
    x = xlo
    while x <= xhi + 1e-9:
        s.append(f'<line x1="{X(x):.1f}" y1="{MT}" x2="{X(x):.1f}" y2="{MT+PH}" '
                 f'stroke="#eee"/>')
        s.append(f'<text x="{X(x):.1f}" y="{MT+PH+20}" text-anchor="middle" '
                 f'fill="#444">{x:g}</text>')
        x += xs
    y = ylo
    while y <= yhi + 1e-9:
        s.append(f'<line x1="{ML}" y1="{Y(y):.1f}" x2="{ML+PW}" y2="{Y(y):.1f}" '
                 f'stroke="#eee"/>')
        s.append(f'<text x="{ML-10}" y="{Y(y)+4:.1f}" text-anchor="end" '
                 f'fill="#444">{y:.2f}</text>')
        y += ys

    s.append(f'<rect x="{ML}" y="{MT}" width="{PW}" height="{PH}" fill="none" '
             f'stroke="#888"/>')
    s.append(f'<text x="{ML+PW/2:.0f}" y="{H-22}" text-anchor="middle">'
             f'latency (ms / query, single-thread)</text>')
    s.append(f'<text x="22" y="{MT+PH/2:.0f}" text-anchor="middle" '
             f'transform="rotate(-90 22 {MT+PH/2:.0f})">recall@10</text>')

    # curves
    for method, pts in sorted(methods.items()):
        c = COLORS.get(method, "#2ca02c")
        path = " ".join(f'{"M" if i==0 else "L"}{X(p[2]):.1f},{Y(p[1]):.1f}'
                        for i, p in enumerate(pts))
        s.append(f'<path d="{path}" fill="none" stroke="{c}" stroke-width="2"/>')
        for ef, rec, lat in pts:
            s.append(f'<circle cx="{X(lat):.1f}" cy="{Y(rec):.1f}" r="3.5" '
                     f'fill="{c}"/>')
        # label the first and last point with their ef
        for ef, rec, lat in (pts[0], pts[-1]):
            s.append(f'<text x="{X(lat)+5:.1f}" y="{Y(rec)-6:.1f}" fill="{c}" '
                     f'font-size="10">ef={ef}</text>')

    # legend
    lx, ly = ML + PW + 22, MT + 10
    for i, (method, _) in enumerate(sorted(methods.items())):
        c = COLORS.get(method, "#2ca02c")
        yy = ly + i * 22
        s.append(f'<line x1="{lx}" y1="{yy}" x2="{lx+24}" y2="{yy}" '
                 f'stroke="{c}" stroke-width="2"/>')
        s.append(f'<circle cx="{lx+12}" cy="{yy}" r="3.5" fill="{c}"/>')
        s.append(f'<text x="{lx+30}" y="{yy+4}">{method}</text>')
    s.append('<text x="%d" y="%d" font-size="10" fill="#666">'
             'points: ef=40..400</text>' % (lx, ly + 2 * 22 + 6))
    s.append('</svg>')
    return "\n".join(s)


def main():
    data = parse(sys.argv[1] if len(sys.argv) > 1 else "/tmp/plot_data.txt")
    outdir = sys.argv[2] if len(sys.argv) > 2 else "."
    for tag, methods in data.items():
        out = f"{outdir}/recall_latency_{tag}.svg"
        open(out, "w").write(svg_plot(tag, methods))
        print("wrote", out)
        for m, pts in sorted(methods.items()):
            print(f"  {m:8s}: " +
                  "  ".join(f"ef{ef}:{rec:.3f}@{lat:.2f}ms" for ef, rec, lat in pts))


if __name__ == "__main__":
    main()
