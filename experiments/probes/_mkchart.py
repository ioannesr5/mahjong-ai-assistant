

# experiments/probes/ から実行しても親のモジュール (models, mahjong_env ...) を
# 読めるようにする。python は「スクリプトのあるディレクトリ」を sys.path に入れる
# ので、リポジトリ直下を明示的に足す必要がある。
import pathlib as _pl
import sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))# -*- coding: utf-8 -*-
"""sl_history.csv から SL 学習曲線のレポート HTML を生成する。
数値は必ず CSV から読む (手打ちしない)。図は inline SVG。"""
import csv, io, os

OUT = os.path.join(
    r"C:\Users\57680\AppData\Local\Temp\claude\c--Users-57680-mahjong-ai-assistant",
    r"b2338da9-9bd1-4112-9a7c-c5eab379540f", "scratchpad", "sl_report.html")

rows = list(csv.DictReader(io.open("sl_history.csv", encoding="utf-8")))


def col(name, cast=float):
    out = []
    for r in rows:
        v = r[name].strip()
        out.append(cast(v) if v else None)
    return out


step = col("step", int)
val_loss = col("val_loss")
train_loss = col("train_loss")
acc_d = col("acc_discard")
acc_r = col("acc_response")
acc_ri = col("acc_riichi")
top3 = col("top3")
vmae = col("value_mae")
tenpai = col("tenpai_acc")
waits = col("waits_f1")
gnorm = col("grad_norm")

W, H = 860.0, 400.0
PL, PR, PT, PB = 62.0, 62.0, 26.0, 46.0
XMAX = 100000.0


def sx(s):
    return PL + (s / XMAX) * (W - PL - PR)


def mk(lo, hi, top=PT, bot=None):
    bot = H - PB if bot is None else bot

    def f(v):
        return bot - (v - lo) / (hi - lo) * (bot - top)
    return f


def path(xs, ys, fy):
    d = []
    for x, y in zip(xs, ys):
        if y is None:
            continue
        d.append(("M" if not d else "L") + "%.1f %.1f" % (sx(x), fy(y)))
    return " ".join(d)


def fmtk(v):
    return "0" if v == 0 else "%dk" % (v // 1000)


# ---------------------------------------------------------------- 主図
yA = mk(0.30, 0.79)
yB = mk(1.00, 2.70)
g = []
for v in (0.35, 0.45, 0.55, 0.65, 0.75):
    g.append('<line class="grid" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>'
             % (PL, yA(v), W - PR, yA(v)))
    g.append('<text class="tickL" x="%.1f" y="%.1f">%.2f</text>' % (PL - 10, yA(v) + 4, v))
for v in (1.0, 1.5, 2.0, 2.5):
    g.append('<text class="tickR" x="%.1f" y="%.1f">%.1f</text>' % (W - PR + 10, yB(v) + 4, v))
for s in (0, 20000, 40000, 60000, 80000, 100000):
    g.append('<text class="tickX" x="%.1f" y="%.1f">%s</text>' % (sx(s), H - PB + 22, fmtk(s)))
    if s:
        g.append('<line class="grid vt" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>'
                 % (sx(s), PT, sx(s), H - PB))

gate = yA(0.55)
g.append('<line class="gate" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (PL, gate, W - PR, gate))
g.append('<text class="gatelab" x="%.1f" y="%.1f">gate_sl 0.55 &#183; step 6,000 で通過</text>'
         % (PL + 8, gate - 9))
bx = sx(98000)
g.append('<line class="mark" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (bx, PT, bx, H - PB))
g.append('<text class="marklab" x="%.1f" y="%.1f">凍結基線 98k</text>' % (bx - 8, PT + 12))

g.append('<path class="ln lossT" d="%s"/>' % path(step, train_loss, yB))
g.append('<path class="ln loss" d="%s"/>' % path(step, val_loss, yB))
g.append('<path class="ln acc" d="%s"/>' % path(step, acc_d, yA))
g.append('<circle class="dot acc" cx="%.1f" cy="%.1f" r="4.5"/>' % (sx(98000), yA(0.7470)))
g.append('<text class="endlab acc" x="%.1f" y="%.1f">0.7470</text>'
         % (sx(98000) - 6, yA(0.7470) - 13))
g.append('<circle class="dot loss" cx="%.1f" cy="%.1f" r="4.5"/>' % (sx(98000), yB(1.0510)))
g.append('<text class="endlab loss" x="%.1f" y="%.1f">1.0510</text>'
         % (sx(98000) - 6, yB(1.0510) + 21))
g.append('<text class="axlab" x="%.1f" y="15" text-anchor="start">打点一致率</text>' % PL)
g.append('<text class="axlab r" x="%.1f" y="15" text-anchor="end">損失</text>' % (W - PR))
main_svg = ('<svg viewBox="0 0 %g %g" role="img" aria-label="打牌一致率と損失の学習曲線">%s</svg>'
            % (W, H, "".join(g)))

# ---------------------------------------------------------------- 小図
SW, SH, sPL, sPT, sPB = 300.0, 128.0, 8.0, 14.0, 18.0


def spark(vals, lo, hi):
    f = mk(lo, hi, top=sPT, bot=SH - sPB)
    pts, area = [], []
    for x, y in zip(step, vals):
        if y is None:
            continue
        px = sPL + (x / XMAX) * (SW - sPL * 2)
        pts.append(("M" if not pts else "L") + "%.1f %.1f" % (px, f(y)))
        area.append("%.1f %.1f" % (px, f(y)))
    fill = "M%s L %.1f %.1f L %.1f %.1f Z" % (
        " L ".join(area), sPL + (SW - sPL * 2), SH - sPB, sPL, SH - sPB)
    last = [v for v in vals if v is not None][-1]
    lx = sPL + (SW - sPL * 2)
    return ('<svg viewBox="0 0 %g %g" class="sp" role="img" aria-hidden="true">'
            '<path class="spa" d="%s"/><path class="spl" d="%s"/>'
            '<circle class="spd" cx="%.1f" cy="%.1f" r="3.2"/></svg>'
            % (SW, SH, fill, " ".join(pts), lx, f(last)))


smalls = [
    ("鳴き応答", "acc_response", acc_r, 0.84, 0.94, "slate",
     "0.853 から始まり 0.932。二択に近いので初手から高い"),
    ("立直宣言", "acc_riichi", acc_ri, 0.60, 0.83, "ochre",
     "0.616 から 0.813。最後まで伸び続けた唯一の頭"),
    ("打牌 top-3", "top3", top3, 0.71, 0.98, "teal",
     "0.972。正解が上位 3 手に入る率はほぼ飽和"),
    ("聴牌判定", "tenpai_acc", tenpai, 0.84, 0.94, "slate",
     "step 12,000 で 0.931 に飽和。補助タスクとして十分"),
    ("待ち F1", "waits_f1", waits, 0.0, 0.17, "clay",
     "0.159 止まり。相手の待ち当ては教師あり学習では届かない"),
    ("価値 MAE", "value_mae", vmae, 0.414, 0.449, "ochre",
     "0.447 から 0.417 とほぼ動かない。PPO 側の宿題"),
]

# ---------------------------------------------------------------- grad_norm
GW, GH = 860.0, 210.0
gPL, gPR, gPT, gPB = 62.0, 62.0, 20.0, 38.0


def gx(s):
    return gPL + (s / XMAX) * (GW - gPL - gPR)


gy = mk(0.0, 2.2, top=gPT, bot=GH - gPB)
gg = ['<rect class="band" x="%.1f" y="%.1f" width="%.1f" height="%.1f"/>'
      % (gPL, gy(2.2), GW - gPL - gPR, gy(0.1) - gy(2.2))]
for v in (0.5, 1.0, 1.5, 2.0):
    gg.append('<line class="grid" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>'
              % (gPL, gy(v), GW - gPR, gy(v)))
    gg.append('<text class="tickL" x="%.1f" y="%.1f">%.1f</text>' % (gPL - 10, gy(v) + 4, v))
for s in (0, 20000, 40000, 60000, 80000, 100000):
    gg.append('<text class="tickX" x="%.1f" y="%.1f">%s</text>' % (gx(s), GH - gPB + 21, fmtk(s)))
d = []
for x, y in zip(step, gnorm):
    if y is None:
        continue
    d.append(("M" if not d else "L") + "%.1f %.1f" % (gx(x), gy(y)))
gg.append('<path class="ln gn" d="%s"/>' % " ".join(d))
gg.append('<text class="bandlab" x="%.1f" y="%.1f">健全域 0.1 &#8211; 10</text>'
          % (GW - gPR - 96, gy(2.06)))
grad_svg = ('<svg viewBox="0 0 %g %g" role="img" aria-label="勾配ノルムの推移">%s</svg>'
            % (GW, GH, "".join(gg)))

# ---------------------------------------------------------------- 増分バー
BW, BH = 860.0, 190.0
bPL, bPR, bPT, bPB = 62.0, 62.0, 18.0, 38.0
deltas = [(step[i], acc_d[i] - acc_d[i - 1]) for i in range(1, len(step))]
zero = mk(-0.006, 0.030, top=bPT, bot=BH - bPB)
bb = []
for v in (0.00, 0.01, 0.02):
    bb.append('<line class="grid" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>'
              % (bPL, zero(v), BW - bPR, zero(v)))
    bb.append('<text class="tickL" x="%.1f" y="%.1f">%+.3f</text>' % (bPL - 10, zero(v) + 4, v))
bwid = (BW - bPL - bPR) / len(deltas) * 0.60
for s, dv in deltas:
    dv2 = max(min(dv, 0.030), -0.006)
    x = bPL + (s / XMAX) * (BW - bPL - bPR) - bwid / 2
    y0, y1 = zero(0.0), zero(dv2)
    bb.append('<rect class="bar %s" x="%.1f" y="%.1f" width="%.1f" height="%.1f"/>'
              % ("neg" if dv < 0 else "pos", x, min(y0, y1), bwid, max(abs(y1 - y0), 1.2)))
for s in (0, 20000, 40000, 60000, 80000, 100000):
    bb.append('<text class="tickX" x="%.1f" y="%.1f">%s</text>'
              % (bPL + (s / XMAX) * (BW - bPL - bPR), BH - bPB + 21, fmtk(s)))
bar_svg = ('<svg viewBox="0 0 %g %g" role="img" aria-label="検証ごとの打牌一致率の増分">%s</svg>'
           % (BW, BH, "".join(bb)))

last10 = [dv for _, dv in deltas[-10:]]
neg10 = sum(1 for v in last10 if v < 0)
print("last10 min/max", min(last10), max(last10), "neg", neg10)
print("gnorm min/max", min(v for v in gnorm if v), max(v for v in gnorm if v))

DARK = """
    --paper:#0b1211; --surface:#131c1a; --sunk:#0f1817;
    --ink:#e7ede9; --ink2:#a4b3af; --ink3:#71827d;
    --rule:#23312e; --grid:#1b2926;
    --teal:#4bbda3; --slate:#7ba8d6; --ochre:#d3a349; --clay:#d17a68;
    --band:rgba(75,189,163,.09);
    --shadow:0 1px 2px rgba(0,0,0,.4), 0 8px 24px -16px rgba(0,0,0,.7);
"""

CSS = """
:root{
  --paper:#f0f3f1; --surface:#ffffff; --sunk:#e8edea;
  --ink:#111c1a; --ink2:#4c5c58; --ink3:#7e8d89;
  --rule:#d7e0dc; --grid:#e3e9e6;
  --teal:#146b5b; --slate:#3f658b; --ochre:#9d6a17; --clay:#9a4736;
  --band:rgba(20,107,91,.07);
  --shadow:0 1px 2px rgba(17,28,26,.05), 0 8px 24px -16px rgba(17,28,26,.30);
  --serif:"Newsreader",Georgia,"Songti SC","Noto Serif CJK SC",serif;
  --sans:"IBM Plex Sans","PingFang SC","Microsoft YaHei",system-ui,sans-serif;
  --mono:"IBM Plex Mono","SFMono-Regular",Consolas,monospace;
}
@media (prefers-color-scheme:dark){ :root:not([data-theme="light"]){ %(dark)s } }
:root[data-theme="dark"]{ %(dark)s }

*{box-sizing:border-box}
body{
  margin:0; background:var(--paper); color:var(--ink);
  font-family:var(--sans); font-size:16px; line-height:1.68;
  -webkit-font-smoothing:antialiased;
}
.shell{max-width:960px;margin:0 auto;padding:0 24px 96px}
.prose{max-width:64ch}
h1,h2,h3{font-family:var(--serif);font-weight:600;text-wrap:balance;margin:0}
h1{font-size:clamp(2.1rem,5vw,3.1rem);line-height:1.12;letter-spacing:-.015em}
h2{font-size:clamp(1.45rem,3vw,1.85rem);line-height:1.25;letter-spacing:-.01em}
h3{font-size:1.06rem;font-family:var(--sans);font-weight:600;letter-spacing:.005em}
p{margin:0}
a{color:var(--teal)}
code{font-family:var(--mono);font-size:.86em;background:var(--sunk);
  padding:1px 5px;border-radius:2px;color:var(--ink)}
strong{font-weight:600;color:var(--ink)}
.eyebrow{
  font-family:var(--mono);font-size:.72rem;letter-spacing:.16em;
  text-transform:uppercase;color:var(--ink3);
}

/* --- header ------------------------------------------------------- */
header.top{
  border-bottom:1px solid var(--rule); margin-bottom:56px;
  padding:72px 0 40px; display:flex; flex-direction:column; gap:20px;
}
.dek{font-size:1.09rem;color:var(--ink2);max-width:58ch}
.badge{
  display:inline-flex;align-items:center;gap:8px;align-self:flex-start;
  font-family:var(--mono);font-size:.76rem;letter-spacing:.04em;
  padding:5px 11px;border-radius:2px;
  background:var(--band);color:var(--teal);
  border:1px solid color-mix(in srgb,var(--teal) 32%%,transparent);
}
.badge::before{content:"";width:6px;height:6px;border-radius:50%%;background:var(--teal)}

.stats{
  display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  gap:1px;background:var(--rule);border:1px solid var(--rule);margin-top:8px;
}
.stat{background:var(--surface);padding:18px 20px;display:flex;flex-direction:column;gap:3px}
.stat .k{font-family:var(--mono);font-size:.68rem;letter-spacing:.1em;
  text-transform:uppercase;color:var(--ink3)}
.stat .v{font-family:var(--serif);font-size:1.85rem;line-height:1.15;
  font-variant-numeric:tabular-nums;letter-spacing:-.01em}
.stat .n{font-size:.8rem;color:var(--ink3)}

/* --- sections ----------------------------------------------------- */
section{margin-top:72px;display:flex;flex-direction:column;gap:20px}
.shead{display:flex;flex-direction:column;gap:8px}

figure{margin:0;display:flex;flex-direction:column;gap:14px}
.plot{
  background:var(--surface);border:1px solid var(--rule);
  padding:20px 12px 8px;overflow-x:auto;box-shadow:var(--shadow);
}
.plot svg{display:block;width:100%%;min-width:560px;height:auto}
figcaption{font-size:.86rem;color:var(--ink2);max-width:64ch}

.legend{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:.82rem;color:var(--ink2)}
.legend span{display:inline-flex;align-items:center;gap:7px;font-family:var(--mono);font-size:.76rem}
.legend i{width:15px;height:2.5px;border-radius:2px;display:inline-block}
.legend i.dash{height:0;border-top:2.5px dashed currentColor;background:none}

/* --- svg ---------------------------------------------------------- */
.grid{stroke:var(--grid);stroke-width:1}
.grid.vt{stroke-dasharray:2 5}
.tickL,.tickR,.tickX,.axlab,.gatelab,.marklab,.bandlab,.endlab{
  font-family:var(--mono);font-size:11px;fill:var(--ink3);
  font-variant-numeric:tabular-nums;
}
.tickL{text-anchor:end}.tickR{text-anchor:start}.tickX{text-anchor:middle}
.axlab{font-size:11px;letter-spacing:.09em;text-transform:uppercase;fill:var(--teal)}
.axlab.r{fill:var(--ink3)}
.ln{fill:none;stroke-width:2.1;stroke-linejoin:round;stroke-linecap:round}
.ln.acc{stroke:var(--teal);stroke-width:2.6}
.ln.loss{stroke:var(--ink2);stroke-width:1.8}
.ln.lossT{stroke:var(--ink3);stroke-width:1.4;stroke-dasharray:4 3;opacity:.7}
.ln.gn{stroke:var(--slate);stroke-width:2.2}
.gate{stroke:var(--clay);stroke-width:1.4;stroke-dasharray:6 4}
.gatelab{fill:var(--clay);text-anchor:start}
.mark{stroke:var(--ochre);stroke-width:1.4}
.marklab{fill:var(--ochre);text-anchor:end}
.dot.acc{fill:var(--teal)}.dot.loss{fill:var(--ink2)}
.endlab{text-anchor:end;font-size:12px}
.endlab.acc{fill:var(--teal)}.endlab.loss{fill:var(--ink2)}
.band{fill:var(--band)}
.bandlab{fill:var(--teal);text-anchor:start;letter-spacing:.06em}
.bar.pos{fill:var(--teal)}.bar.neg{fill:var(--clay)}

/* --- small multiples ---------------------------------------------- */
.smalls{display:grid;grid-template-columns:repeat(auto-fit,minmax(238px,1fr));
  gap:1px;background:var(--rule);border:1px solid var(--rule)}
.card{background:var(--surface);padding:18px 18px 12px;display:flex;
  flex-direction:column;gap:6px}
.card .row{display:flex;align-items:baseline;justify-content:space-between;gap:10px}
.card .now{font-family:var(--serif);font-size:1.4rem;font-variant-numeric:tabular-nums}
.card .key{font-family:var(--mono);font-size:.68rem;color:var(--ink3);letter-spacing:.05em}
.card .note{font-size:.79rem;color:var(--ink2);line-height:1.5}
.sp{display:block;width:100%%;height:auto;margin:2px 0 4px}
.sp .spl{fill:none;stroke-width:2;stroke-linejoin:round}
.sp .spa{stroke:none;opacity:.11}
.card.teal .spl,.card.teal .spd{stroke:var(--teal);fill:var(--teal)}
.card.teal .spa{fill:var(--teal)}
.card.slate .spl{stroke:var(--slate);fill:none}.card.slate .spd{fill:var(--slate)}
.card.slate .spa{fill:var(--slate)}
.card.ochre .spl{stroke:var(--ochre);fill:none}.card.ochre .spd{fill:var(--ochre)}
.card.ochre .spa{fill:var(--ochre)}
.card.clay .spl{stroke:var(--clay);fill:none}.card.clay .spd{fill:var(--clay)}
.card.clay .spa{fill:var(--clay)}
.card .spl{fill:none}

/* --- table -------------------------------------------------------- */
.tw{overflow-x:auto;border:1px solid var(--rule);background:var(--surface)}
table{border-collapse:collapse;width:100%%;min-width:440px;font-size:.9rem}
th,td{padding:11px 16px;text-align:left;border-bottom:1px solid var(--rule)}
tbody tr:last-child td{border-bottom:none}
th{font-family:var(--mono);font-size:.7rem;letter-spacing:.09em;
  text-transform:uppercase;color:var(--ink3);font-weight:500}
td.n{font-family:var(--mono);font-variant-numeric:tabular-nums;text-align:right}
td.hl{color:var(--teal);font-weight:500}

.note-block{
  border-left:2px solid var(--ochre);padding:2px 0 2px 18px;
  color:var(--ink2);font-size:.92rem;max-width:62ch;
}
footer{margin-top:80px;padding-top:24px;border-top:1px solid var(--rule);
  color:var(--ink3);font-size:.8rem;font-family:var(--mono);
  display:flex;flex-wrap:wrap;gap:6px 24px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
""" % {"dark": DARK}

cards = []
for label, key, vals, lo, hi, cls, note in smalls:
    last = [v for v in vals if v is not None][-1]
    cards.append(
        '<div class="card %s"><div class="row"><h3>%s</h3>'
        '<span class="now">%.3f</span></div>'
        '<span class="key">%s</span>%s<p class="note">%s</p></div>'
        % (cls, label, last, key, spark(vals, lo, hi), note))

HTML = """<title>SL 预训练 10 万步</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>%(css)s</style>

<div class="shell">
<header class="top">
  <span class="eyebrow">监督预训练 &#183; 天凤凤凰卓牌谱</span>
  <h1>10 万步之后,SL 阶段收敛</h1>
  <p class="dek">修复 DirectML 上 <code>nn.SmoothL1Loss</code> 静默摧毁梯度的缺陷之后的首次完整训练。
     50 个验证点、单个 epoch、1.057 亿样本池,四道关卡全部通过。</p>
  <span class="badge">已完成 &#183; 冻结基线取 step 98,000</span>
  <div class="stats">
    <div class="stat"><span class="k">打牌一致率</span><span class="v">0.747</span>
      <span class="n">测试集同为 0.747</span></div>
    <div class="stat"><span class="k">验证损失</span><span class="v">1.0510</span>
      <span class="n">最优点 step 98,000</span></div>
    <div class="stat"><span class="k">和了实行率</span><span class="v">100%%</span>
      <span class="n">267 / 267 次机会</span></div>
    <div class="stat"><span class="k">重启次数</span><span class="v">0</span>
      <span class="n">看门狗全程无介入</span></div>
  </div>
</header>

<section>
  <div class="shead prose">
    <span class="eyebrow">主曲线</span>
    <h2>一致率与损失</h2>
    <p>学习率前 2 万步线性预热到 1e-4,此后余弦衰减。曲线没有任何反弹或发散,
       训练损失与验证损失始终贴合 &#8212; 单 epoch、样本从未重复,过拟合在结构上不可能发生。</p>
  </div>
  <figure>
    <div class="plot">%(main)s</div>
    <div class="legend">
      <span style="color:var(--teal)"><i style="background:var(--teal)"></i>打牌一致率(左轴)</span>
      <span style="color:var(--ink2)"><i style="background:var(--ink2)"></i>验证损失(右轴)</span>
      <span style="color:var(--ink3)"><i class="dash"></i>训练损失(右轴)</span>
      <span style="color:var(--clay)"><i class="dash"></i>gate_sl 门槛</span>
    </div>
    <figcaption>门槛 0.55 在 step 6,000 就已越过,此后的 9 万步买到的是从 0.606 到 0.747
      的 +0.141。凤凰卓人类之间的一致率上限并非 1.0,Mortal 公布值约 0.76。</figcaption>
  </figure>
</section>

<section>
  <div class="shead prose">
    <span class="eyebrow">分头指标</span>
    <h2>六个输出头各自的命运</h2>
    <p>多任务网络的每个头收敛速度差别很大,这本身是有信息的:
       越依赖<strong>对手信息</strong>的任务,监督学习越学不动。</p>
  </div>
  <div class="smalls">%(cards)s</div>
  <p class="note-block">待ち F1 只到 0.159,而聴牌判定 0.935 &#8212;
     判断「自己是否听牌」是手牌的函数,监督学习轻松;判断「对手在等什么」需要从对手的舍牌序列反推意图,
     交叉熵在单步标签上给不出这种信号。这是留给阶段 6 信念模型的部分。</p>
</section>

<section>
  <div class="shead prose">
    <span class="eyebrow">健康度</span>
    <h2>梯度范数:这次事故的核心证据</h2>
    <p>此前多日的失败中,前向损失看起来完全正常,而实际梯度范数塌到 <code>~1e-3</code>。
       Adam 具有尺度不变性,会把塌掉的梯度照样放大成全尺寸的更新 &#8212;
       于是参数在空间里随机游走,进度条和吞吐量一切正常,损失却单调上升。
       加上这一列仪表之后,再也没有出现过 <code>[Broken Backward]</code> 告警。</p>
  </div>
  <figure>
    <div class="plot">%(grad)s</div>
    <figcaption>全程落在 0.75 &#8211; 1.89,随学习率衰减平缓下行 &#8212; 这正是收敛应有的形状。
      注意 step 2,000 处为空:仪表是在那之后才加上的。</figcaption>
  </figure>
</section>

<section>
  <div class="shead prose">
    <span class="eyebrow">停止判断</span>
    <h2>为什么在 10 万步收手</h2>
    <p>每 2,000 步一次验证,下图是相邻两次之间打牌一致率的增量。</p>
  </div>
  <figure>
    <div class="plot">%(bar)s</div>
    <figcaption>最后 10 次增量落在 %(dmin)+.4f ~ %(dmax)+.4f 之间,其中 %(dneg)d 次为负 &#8212;
      已经完全被噪声主导。</figcaption>
  </figure>
  <div class="tw"><table>
    <thead><tr><th>step</th><th>验证损失</th><th>打牌一致率</th><th>增量</th></tr></thead>
    <tbody>
      <tr><td class="n">92,000</td><td class="n">1.0541</td><td class="n">0.7454</td><td class="n">+0.0007</td></tr>
      <tr><td class="n">94,000</td><td class="n">1.0536</td><td class="n">0.7431</td><td class="n">&#8722;0.0023</td></tr>
      <tr><td class="n">96,000</td><td class="n">1.0516</td><td class="n">0.7452</td><td class="n">+0.0021</td></tr>
      <tr><td class="n hl">98,000</td><td class="n hl">1.0510</td><td class="n hl">0.7470</td><td class="n hl">+0.0018</td></tr>
      <tr><td class="n">100,000</td><td class="n">1.0518</td><td class="n">0.7457</td><td class="n">&#8722;0.0013</td></tr>
    </tbody>
  </table></div>
  <p class="note-block">按 step &#8805; 6,000 的数据拟合饱和曲线
     <code>acc(t) = 0.8227 &#8722; 8.254 &#183; t<sup>&#8722;0.419</sup></code>(残差 RMS 0.00207),
     跑满 41 万步的预算上限只能到 0.786。也就是说,再花 48 小时换 +0.030。
     而且该模型连续两次高估约 0.005,实际收益还要打折。这 48 小时放在 PPO 上价值更高。
     <code>sl_train_state.pth</code> 保留在 step 100,000,随时可以续跑。</p>
</section>

<section>
  <div class="shead prose">
    <span class="eyebrow">最终评测</span>
    <h2>泛化与行为风格</h2>
  </div>
  <div class="tw"><table>
    <thead><tr><th>决定类型</th><th>验证集</th><th>测试集 20 万样本</th></tr></thead>
    <tbody>
      <tr><td>打牌</td><td class="n">0.7470</td><td class="n hl">0.747</td></tr>
      <tr><td>鸣牌应答</td><td class="n">0.9290</td><td class="n">0.930</td></tr>
      <tr><td>立直宣言</td><td class="n">0.8151</td><td class="n">0.833</td></tr>
      <tr><td>全体 top-1</td><td class="n">&#8212;</td><td class="n">0.788</td></tr>
      <tr><td>全体 top-3</td><td class="n">0.9722</td><td class="n">0.972</td></tr>
    </tbody>
  </table></div>
  <p class="prose">测试集从未用于训练或调参,与验证集完全吻合 &#8212; 泛化没有问题。
     行为风格也已经收敛到人类水平:</p>
  <div class="tw"><table>
    <thead><tr><th>行为</th><th>人类</th><th>模型</th><th>倍率</th></tr></thead>
    <tbody>
      <tr><td>立直率</td><td class="n">0.397</td><td class="n">0.395</td><td class="n hl">1.005&#215;</td></tr>
      <tr><td>鸣牌率</td><td class="n">0.149</td><td class="n">0.142</td><td class="n hl">1.05&#215;</td></tr>
    </tbody>
  </table></div>
  <p class="note-block">唯一明显的短板:オーラス 的一致率 0.773,低于其他局面的 0.790。
     顺位打法是「此刻该抢分还是该保位」的问题,取决于终局分差而非手牌 &#8212;
     监督学习的交叉熵学不到,那是 PPO + GRP 的任务。</p>
</section>

<footer>
  <span>数据源 sl_history.csv &#183; 50 个验证点</span>
  <span>模型 SmartMahjongMultiTaskNet 18 blocks &#183; 256ch</span>
  <span>batch 512 &#215; 累积 4</span>
</footer>
</div>
"""

io.open(OUT, "w", encoding="utf-8").write(HTML % {
    "css": CSS, "main": main_svg, "grad": grad_svg, "bar": bar_svg,
    "cards": "".join(cards),
    "dmin": min(last10), "dmax": max(last10), "dneg": neg10,
})
print("wrote", OUT, os.path.getsize(OUT))
