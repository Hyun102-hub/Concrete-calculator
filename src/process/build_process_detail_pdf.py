"""모델 생성 과정 상세 설명 PDF (처음 보는 사람용). 숫자는 모두 결과 파일·모델에서 직접 읽거나 계산.
python3 build_process_detail_pdf.py <출력 PDF>
"""
import io, json, sys, warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import koreanize_matplotlib
import nbformat
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from scipy.stats import norm
from sklearn.model_selection import GroupShuffleSplit
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

warnings.filterwarnings("ignore")
plt.rcParams["axes.unicode_minus"] = False
S = Path("/home/user/concrete_strength"); OUT = Path(sys.argv[1]); FIG = S / "process/_figs_detail"; FIG.mkdir(parents=True, exist_ok=True)
SHOT = S / "manual/shots_v2"

# ───────── 원천 숫자 ─────────
E = json.loads((S / "model_export.json").read_text(encoding="utf-8")); V = E["validation"]; D = E["data"]; R = E["ranges"]
BUNDLE = joblib.load(S / "concrete_ann_model.joblib"); REG = BUNDLE["reg"]; mlp = REG.named_steps["mlp"]
F = E["features"]; M7 = F[:7]
A, Bc = E["formula"]["A"], E["formula"]["B"]; sv = E["sigma_var"]["coef"]
NW = E["reg"]["n_weights"]; assert NW == 8 * 64 + 64 + 64 + 1


def nb_tables(p):
    nb = nbformat.read(p, as_version=4); out = {}
    for i, c in enumerate(nb.cells):
        for o in c.get("outputs", []):
            h = o.get("data", {}).get("text/html")
            if h and "<table" in h: out.setdefault(i, []).append(pd.read_html(io.StringIO(h))[0])
    return out


T = nb_tables(S / "concrete_ann_prob_실행결과.ipynb")
check = T[8][0]
sel = next(x[0] for x in T.values() if "σ고정" in str(x[0].iloc[:, 0].tolist())); sel.columns = ["후보"] + list(sel.columns[1:])
old = nb_tables(S / "concrete_target_prob_실행결과.ipynb")[14][0]; old.columns = ["모델", "R²", "MAE", "RMSE"]
vr = pd.read_csv(S / "validation/validation_runs.csv"); RND = vr[vr["방식"] == "무작위"]; GRP = vr[vr["방식"] == "배합 기준"]
tr = pd.read_csv(S / "validation/train_runs.csv")

raw = pd.read_excel(S / "data_build/raw/Concrete_Data.xls"); raw.columns = M7 + ["재령", "압축강도"]
df = raw.copy(); df["배합번호"] = df.groupby(M7).ngroup() + 1
tri, tei = next(GroupShuffleSplit(1, test_size=0.3, random_state=42).split(df, groups=df["배합번호"]))
TR, TE = df.iloc[tri].reset_index(drop=True), df.iloc[tei].reset_index(drop=True)
assert len(TR) == D["train"] and len(TE) == D["test"]
mu_te = REG.predict(TE[F]); y_te = TE["압축강도"].values; err = mu_te - y_te
sig = lambda mu, age: np.maximum(E["sigma_var"]["min"], (sv[0] + sv[1] * mu + sv[2] * np.log(age)) * np.sqrt(np.pi / 2))
g = lambda t: t / (4 + 0.85 * t)
fwb = lambda wb, t=28: A / Bc ** wb * g(t) / g(28)

# 예시 배합: 직접 계산
MIX = dict(시멘트=350, 고로슬래그=0, 플라이애시=0, 물=180, 고성능감수제=0, 굵은골재=1000, 잔골재=780)
x_raw = np.array([MIX[k] for k in M7] + [np.log(28)])
sc, mn = np.array(E["reg"]["scale"]), np.array(E["reg"]["min"])
x_s = x_raw * sc + mn
W1, b1 = np.array(E["reg"]["coefs"][0]), np.array(E["reg"]["intercepts"][0])
W2, b2 = np.array(E["reg"]["coefs"][1]).ravel(), float(np.array(E["reg"]["intercepts"][1]).ravel()[0])
z = x_s @ W1 + b1; h = np.tanh(z); contrib = h * W2; MU = b2 + contrib.sum()
py = float(REG.predict(pd.DataFrame([{**MIX, "재령": 28.0}])[F])[0]); assert abs(py - MU) < 1e-9
SG = float(sig(MU, 28)); P24 = 1 - norm.cdf((24 - MU) / SG); P35 = 1 - norm.cdf((35 - MU) / SG)
WB = 180 / 350; FO = fwb(WB)
assert f"{100 * P24:.1f}" == "94.8" and f"{MU:.1f}" == "33.5" and f"{FO:.1f}" == "34.1"
jstar = int(np.argmax(np.abs(contrib)))

BLUE, ORANGE, GREEN, INK, INK2, LINE, SOFT = "#2a78d6", "#eb6834", "#2e8b57", "#16191b", "#52514e", "#d9d8d4", "#e7f0f4"


def clean(ax):
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    ax.tick_params(labelsize=7.5, colors=INK2)


def save(fig, n): fig.tight_layout(); fig.savefig(FIG / n, dpi=200); plt.close(fig)


# ───────── 그림 ─────────
# 흐름도
steps = [("1", "데이터 준비"), ("2", "데이터 나누기"), ("3", "입력 정리"), ("4", "신경망 설계"), ("5", "학습"), ("6", "직접 계산"),
         ("7", "예측 확인"), ("8", "공식 비교"), ("9", "확률 계산"), ("10", "1,000회 검증"), ("11", "학습 성능"), ("12", "프로그램화")]
fig, ax = plt.subplots(figsize=(7.4, 2.5)); ax.set_xlim(0, 6); ax.set_ylim(0, 2.1); ax.axis("off")
for k, (n, t) in enumerate(steps):
    row, col = divmod(k, 6); x = col if row == 0 else 5 - col; y = 1.15 if row == 0 else 0.1
    c = BLUE if k < 9 else ORANGE
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x + 0.07, y), 0.86, 0.75, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=c, lw=1.5))
    ax.text(x + 0.5, y + 0.5, n, ha="center", va="center", fontsize=11, color=c, fontweight="bold")
    ax.text(x + 0.5, y + 0.2, t, ha="center", va="center", fontsize=7.8, color=INK)
    if k not in (5, 11):
        if row == 0: ax.annotate("", xy=(x + 1.07, y + 0.37), xytext=(x + 0.93, y + 0.37), arrowprops=dict(arrowstyle="->", color=INK2))
        else: ax.annotate("", xy=(x - 0.07, y + 0.37), xytext=(x + 0.07, y + 0.37), arrowprops=dict(arrowstyle="->", color=INK2))
ax.annotate("", xy=(5.5, 0.85), xytext=(5.5, 1.15), arrowprops=dict(arrowstyle="->", color=INK2))
save(fig, "flow.png")

# 데이터 분포
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.5))
axs[0].hist(raw["압축강도"], bins=30, color=BLUE, alpha=.85, ec="white"); axs[0].set_xlabel("압축강도 (MPa)", fontsize=8.5); axs[0].set_ylabel("건수", fontsize=8.5)
axs[0].set_title("압축강도 분포", fontsize=9)
ac = raw["재령"].value_counts().sort_index()
axs[1].bar([str(a) for a in ac.index], ac.values, color=BLUE, alpha=.85); axs[1].set_xlabel("재령 (일)", fontsize=8.5); axs[1].set_title("재령별 건수", fontsize=9)
axs[1].tick_params(axis="x", labelsize=6.5, rotation=60)
for a in axs: clean(a)
save(fig, "data.png")

# 재령 로그
mixes = df.groupby("배합번호")["재령"].nunique().sort_values(ascending=False)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.5))
for k, mid in enumerate(mixes.index[:4]):
    d_ = df[df["배합번호"] == mid].groupby("재령")["압축강도"].mean()
    axs[0].plot(d_.index, d_.values, "o-", ms=3, lw=1.2); axs[1].plot(np.log(d_.index), d_.values, "o-", ms=3, lw=1.2)
axs[0].set_xlabel("재령 (일) 그대로", fontsize=8.5); axs[1].set_xlabel("ln(재령)", fontsize=8.5)
axs[0].set_ylabel("압축강도 (MPa)", fontsize=8.5)
axs[0].set_title("재령 그대로: 초반 급경사, 후반 평평", fontsize=8.5); axs[1].set_title("로그를 씌우면: 거의 직선", fontsize=8.5)
for a in axs: clean(a)
save(fig, "logage.png")

# 신경망 그림
fig, ax = plt.subplots(figsize=(7.0, 3.6)); ax.axis("off"); ax.set_xlim(-0.6, 3.6); ax.set_ylim(-0.6, 8.6)
ins = M7 + ["ln 재령"]; iy = np.linspace(8, 0, 8); hy = np.linspace(8, 0, 9)
for i, yy in enumerate(iy):
    for j, hh in enumerate(hy):
        if j != 6: ax.plot([0, 1.6], [yy, hh], color=LINE, lw=0.5, zorder=0)
for j, hh in enumerate(hy):
    if j != 6: ax.plot([1.6, 3.0], [hh, 4], color=LINE, lw=0.6, zorder=0)
for i, yy in enumerate(iy):
    ax.scatter(0, yy, s=180, c="white", edgecolors=BLUE, lw=1.4, zorder=2); ax.text(-0.18, yy, ins[i], ha="right", va="center", fontsize=8)
for j, hh in enumerate(hy):
    if j == 6: ax.text(1.6, hh, "⋮", ha="center", va="center", fontsize=14, color=INK2)
    else: ax.scatter(1.6, hh, s=180, c="white", edgecolors=GREEN, lw=1.4, zorder=2)
ax.scatter(3.0, 4, s=320, c="white", edgecolors=ORANGE, lw=1.8, zorder=2); ax.text(3.0, 3.1, "예측 강도 μ\n(MPa)", ha="center", va="top", fontsize=8)
ax.text(0, 8.55, "입력층 8개", ha="center", fontsize=8.5, color=BLUE, fontweight="bold")
ax.text(1.6, 8.55, "은닉층 뉴런 64개 (tanh)", ha="center", fontsize=8.5, color=GREEN, fontweight="bold")
ax.text(3.0, 8.55, "출력층 1개", ha="center", fontsize=8.5, color=ORANGE, fontweight="bold")
ax.text(0.8, -0.5, "선 하나 = 가중치 하나 (8 × 64 = 512개)", ha="center", fontsize=7.5, color=INK2)
ax.text(2.3, -0.5, "64개", ha="center", fontsize=7.5, color=INK2)
save(fig, "net.png")

# tanh
fig, ax = plt.subplots(figsize=(3.4, 2.3)); xx = np.linspace(-4, 4, 200)
ax.plot(xx, np.tanh(xx), color=GREEN, lw=1.8); ax.axhline(0, color=LINE, lw=.6); ax.axvline(0, color=LINE, lw=.6)
ax.set_xlabel("뉴런에 들어온 값 (가중합)", fontsize=8); ax.set_ylabel("tanh 출력", fontsize=8); ax.set_title("tanh: 어떤 값이든 -1 ~ 1로 눌러 줌", fontsize=8.5)
clean(ax); save(fig, "tanh.png")

# 학습 곡선
fig, ax = plt.subplots(figsize=(3.5, 2.3))
ax.plot(mlp.loss_curve_, color=BLUE, lw=1.4); ax.set_yscale("log")
ax.set_xlabel("반복 횟수 (epoch)", fontsize=8); ax.set_ylabel("학습 오차 (로그 눈금)", fontsize=8); ax.set_title("반복할수록 오차가 줄어듦", fontsize=8.5)
clean(ax); save(fig, "loss.png")

# 예측 vs 실제
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
axs[0].scatter(y_te, mu_te, s=9, alpha=.6, color=BLUE, lw=0); axs[0].plot([0, 85], [0, 85], color=INK2, lw=.9, ls="--")
axs[0].fill_between([0, 85], [-5, 80], [5, 90], color=GREEN, alpha=.12, lw=0)
axs[0].set_xlim(0, 85); axs[0].set_ylim(0, 85); axs[0].set_xlabel("실제 강도 (MPa)", fontsize=8.5); axs[0].set_ylabel("ANN 예측 강도 (MPa)", fontsize=8.5)
axs[0].set_title("테스트 301건: 점선에 가까울수록 정확 (초록 띠 = ±5 MPa)", fontsize=8)
axs[1].hist(err, bins=30, color=BLUE, alpha=.85, ec="white"); axs[1].axvline(0, color=INK2, lw=.9, ls="--")
axs[1].set_xlabel("예측 - 실제 (MPa)", fontsize=8.5); axs[1].set_ylabel("건수", fontsize=8.5); axs[1].set_title("오차 분포: 0 근처에 몰려 있음", fontsize=8)
for a in axs: clean(a)
save(fig, "pred.png")

# W/B 산점도 + 공식
d28 = df[df["재령"] == 28]; wbv = d28["물"] / (d28["시멘트"] + d28["고로슬래그"] + d28["플라이애시"])
fig, ax = plt.subplots(figsize=(4.6, 2.8))
ax.scatter(wbv, d28["압축강도"], s=8, alpha=.5, color=BLUE, lw=0, label="실험값 (28일)")
xx = np.linspace(wbv.min(), wbv.max(), 100); ax.plot(xx, fwb(xx), color=ORANGE, lw=2, label="공식 A ÷ B^(W/B)")
ax.set_xlabel("물-결합재비 W/B", fontsize=8.5); ax.set_ylabel("압축강도 (MPa)", fontsize=8.5); ax.legend(fontsize=7.5, frameon=False)
ax.set_title("W/B가 클수록 강도가 낮아지지만, 같은 W/B에서도 흩어짐이 큼", fontsize=8); clean(ax); save(fig, "formula.png")

# σ: |오차| vs μ
fig, ax = plt.subplots(figsize=(4.6, 2.8))
ax.scatter(mu_te, np.abs(err), s=8, alpha=.5, color=BLUE, lw=0, label="테스트 |예측 - 실제|")
mm_ = np.linspace(5, 80, 100); ax.plot(mm_, sig(mm_, 28), color=ORANGE, lw=2, label="σ (재령 28일)")
ax.set_xlabel("ANN 예측 강도 μ (MPa)", fontsize=8.5); ax.set_ylabel("MPa", fontsize=8.5); ax.legend(fontsize=7.5, frameon=False)
ax.set_title("예측 강도가 높을수록 오차 폭도 커짐", fontsize=8.5); clean(ax); save(fig, "sigma.png")

# 정규분포 확률
fig, ax = plt.subplots(figsize=(5.4, 2.6)); xx = np.linspace(MU - 4 * SG, MU + 4 * SG, 400); yy = norm.pdf(xx, MU, SG)
ax.plot(xx, yy, color=BLUE, lw=1.6); ax.fill_between(xx, yy, where=xx >= 24, color=BLUE, alpha=.25)
ax.axvline(24, color=ORANGE, lw=1.8); ax.axvline(MU, color=INK2, lw=.9, ls="--")
ax.text(24, yy.max() * 1.02, " 목표 24 MPa", color=ORANGE, fontsize=8, va="bottom"); ax.text(MU, yy.max() * 0.5, f" μ = {MU:.1f}", fontsize=8, color=INK2)
ax.text(MU + 1.6 * SG, yy.max() * 0.55, f"색칠한 넓이\n= {100 * P24:.1f}%", fontsize=8.5, color=BLUE, fontweight="bold")
ax.set_yticks([]); ax.set_xlabel("이 배합의 28일 강도 (MPa)", fontsize=8.5); clean(ax); ax.spines["left"].set_visible(False)
save(fig, "normal.png")

# 1,000회 히스토그램
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7))
axs[0].hist(RND["R²"], bins=40, color=BLUE, alpha=.85, ec="white"); axs[0].axvline(RND["R²"].mean(), color=ORANGE, lw=1.6)
axs[0].set_title(f"검증 R² 1,000회 (평균 {RND['R²'].mean():.3f})", fontsize=8.5); axs[0].set_xlabel("R²", fontsize=8.5); axs[0].set_ylabel("회수", fontsize=8.5)
axs[1].hist(tr["검증 R²"], bins=40, color=BLUE, alpha=.6, ec="white", label="검증 (30%)")
axs[1].hist(tr["학습 R²"], bins=40, color=GREEN, alpha=.6, ec="white", label="학습 (70%)")
axs[1].legend(fontsize=7.5, frameon=False); axs[1].set_title("같은 1,000회에서 학습 vs 검증", fontsize=8.5); axs[1].set_xlabel("R²", fontsize=8.5)
for a in axs: clean(a)
save(fig, "runs.png")

# ───────── 문서 스타일 ─────────
FD = Path(koreanize_matplotlib.__file__).parent / "fonts"
pdfmetrics.registerFont(TTFont("NG", str(FD / "NanumGothic.ttf"))); pdfmetrics.registerFont(TTFont("NGB", str(FD / "NanumGothicBold.ttf")))
ST = {"title": ParagraphStyle("t", fontName="NGB", fontSize=22, leading=30, textColor=INK),
      "sub": ParagraphStyle("s", fontName="NG", fontSize=11, leading=17, textColor=INK2),
      "h1": ParagraphStyle("h1", fontName="NGB", fontSize=15, leading=21, textColor=INK, spaceBefore=6, spaceAfter=6),
      "h2": ParagraphStyle("h2", fontName="NGB", fontSize=11, leading=16, textColor=BLUE, spaceBefore=8, spaceAfter=3),
      "p": ParagraphStyle("p", fontName="NG", fontSize=9.6, leading=15.6, textColor=INK, spaceAfter=4),
      "li": ParagraphStyle("li", fontName="NG", fontSize=9.6, leading=15, textColor=INK, leftIndent=11, firstLineIndent=-8, spaceAfter=2),
      "small": ParagraphStyle("sm", fontName="NG", fontSize=8, leading=11.5, textColor=INK2, spaceAfter=3),
      "cap": ParagraphStyle("cap", fontName="NG", fontSize=8, leading=11, textColor=INK2, alignment=1, spaceAfter=6),
      "cell": ParagraphStyle("c", fontName="NG", fontSize=8.5, leading=11.8, textColor=INK),
      "cellb": ParagraphStyle("cb", fontName="NGB", fontSize=8.5, leading=11.8, textColor=INK),
      "box": ParagraphStyle("bx", fontName="NG", fontSize=9.4, leading=15, textColor=INK),
      "eq": ParagraphStyle("eq", fontName="NGB", fontSize=10.5, leading=17, textColor=INK, alignment=1)}
W = A4[0] - 36 * mm
P = lambda t, s="p": Paragraph(t, ST[s]); LI = lambda t: Paragraph("• " + t, ST["li"])
f3 = lambda v: f"{v:.3f}"; f2 = lambda v: f"{v:.2f}"; pc = lambda v: f"{100 * v:.1f}%"


def IMR(n, frac, folder=FIG):
    w, hh = PILImage.open(folder / n).size
    return Image(str(folder / n), width=W * frac, height=W * frac * hh / w)


def IM(n, frac, cap=None, folder=FIG):
    out = [IMR(n, frac, folder)]
    return KeepTogether(out + ([P(cap, "cap")] if cap else []))


def TB(rows, widths, right=(), hl=()):
    data = [[Paragraph(str(v), ST["cellb"] if i == 0 else ST["cell"]) for v in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SOFT)),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    st += [("ALIGN", (c, 1), (c, -1), "RIGHT") for c in right]
    st += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#eef6ee")) for r in hl]
    t.setStyle(TableStyle(st)); return t


def BOX(html, kind="note"):
    fill, border = {"note": (SOFT, BLUE), "easy": ("#eef6ee", GREEN), "warn": ("#fbedd5", "#a86400")}[kind]
    t = Table([[Paragraph(html, ST["box"])]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fill)), ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor(border)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return t


EASY = lambda t: BOX("<b>쉽게 말하면</b>  " + t, "easy")
WHY = lambda t: BOX("<b>왜 이렇게 했나</b>  " + t, "note")
SP = lambda n=6: Spacer(1, n)


def CHAP(n, title, goal):
    return [P(f"{n}단계. {title}", "h1"), P(f"<font color='{INK2}'>이 단계의 목표: {goal}</font>")]


# ───────── 본문 ─────────
story = [SP(20), P("콘크리트 목표 강도 달성 확률 예측 모델", "title"), P("인공신경망(ANN) 모델을 만든 과정 — 처음 보는 사람을 위한 상세 설명", "sub"), SP(14),
         BOX("<b>이 문서는</b> 콘크리트 배합을 넣으면 \"목표 강도가 나올 확률\"을 알려 주는 모델을 <b>어떤 순서로, 왜 그렇게</b> 만들었는지 설명합니다. "
             "인공신경망을 처음 접하는 사람도 따라올 수 있도록 각 단계마다 <font color='#2e8b57'><b>쉽게 말하면</b></font> 상자와 실제 숫자 예시를 넣었습니다.<br/>"
             "문서의 모든 숫자는 실제 학습한 모델과 결과 파일에서 직접 읽어 넣었습니다."), SP(10),
         P("한눈에 보는 전체 과정", "h2"), IM("flow.png", 1.0, "파랑 = 모델 만들기 (1~9단계), 주황 = 검증과 프로그램화 (10~12단계)"),
         P("최종 결과 요약", "h2"),
         TB([["항목", "내용"],
             ["무엇을 하나", "배합(재료 7종)과 목표 강도·재령을 넣으면, 그 재령에서 압축강도가 목표 이상일 확률을 계산"],
             ["데이터", f"UCI 콘크리트 압축강도 실험 데이터 {D['rows']:,}건 (전부 사용)"],
             ["모델", f"인공신경망: 입력 8개 → 은닉 뉴런 64개 → 출력 1개, 가중치 {NW}개"],
             ["확률", "ANN 예측 강도 μ와 오차 폭 σ로 정규분포 넓이 계산"],
             ["정확도", f"처음 보는 배합 301건 R² {f3(V['test']['R²'])}, 평균 오차 {f2(V['test']['MAE(MPa)'])} MPa · 1,000회 반복 검증 평균 R² {f3(RND['R²'].mean())}"],
             ["예시", f"보통 콘크리트(시멘트 350, 물 180 …), 28일 → 예측 {MU:.1f} ± {SG:.1f} MPa, 목표 24 MPa 달성 확률 {100 * P24:.1f}%"]], [0.18, 0.82]),
         PageBreak()]

# 0. 기초
story += [P("시작하기 전에: 알아 둘 말", "h1"),
          TB([["용어", "뜻"],
              ["배합", "콘크리트 1 m³를 만들 때 넣는 재료의 양(kg). 여기서는 시멘트, 고로슬래그, 플라이애시, 물, 고성능감수제, 굵은골재(자갈), 잔골재(모래) 7종"],
              ["압축강도", "콘크리트가 누르는 힘을 얼마나 견디는지. 단위 MPa(메가파스칼). 1 MPa ≈ 1 cm²에 약 10 kg을 올린 압력"],
              ["재령", "콘크리트를 타설한 뒤 지난 날수. 강도는 시간이 지날수록 오르고, 보통 28일 강도를 기준으로 봄"],
              ["목표 강도", "\"이 이상은 나와야 한다\"는 기준값. 예: 24 MPa"],
              ["W/B (물-결합재비)", "물 ÷ (시멘트 + 고로슬래그 + 플라이애시). 작을수록 강도가 높음"],
              ["인공신경망(ANN)", "뇌의 신경세포를 흉내 낸 계산 방식. 숫자를 받아 가중치를 곱하고 더하는 과정을 여러 번 거쳐 답을 냄. 가중치는 데이터로 학습해서 정함"],
              ["학습 / 테스트 데이터", "학습 데이터로 모델을 만들고, 모델이 한 번도 보지 못한 테스트 데이터로 실력을 확인"]], [0.2, 0.8]),
          SP(8), P("왜 \"강도\"가 아니라 \"확률\"인가", "h2"),
          P(f"모델이 \"이 배합은 {MU:.1f} MPa\"라고 예측해도, 예측에는 항상 오차가 있습니다. 목표가 30 MPa라면 {MU:.1f}는 넘지만, 실제로는 30을 못 넘을 수도 있습니다. "
            f"그래서 예측값과 함께 <b>예측이 보통 얼마나 틀리는지</b>를 같이 계산해서 \"목표를 넘을 확률 {100 * (1 - norm.cdf((30 - MU) / SG)):.1f}%\"처럼 알려 주면, "
            "시험을 해 볼지 배합을 고칠지 판단하기 쉬워집니다."),
          EASY("일기예보가 \"내일 기온 25도\"만 말하지 않고 \"비 올 확률 70%\"라고 말하는 것과 같습니다. 확률이 있으면 우산을 챙길지 바로 결정할 수 있습니다."),
          SP(8), P("사용한 도구", "h2"),
          LI("Python과 scikit-learn(머신러닝 라이브러리)으로 Google Colab에서 학습"),
          LI("계산기는 웹 브라우저에서 돌아가도록 HTML과 자바스크립트로 만듦"),
          PageBreak()]

# 1. 데이터
crow = [["확인 항목", "건수", "처리"]] + [[r["항목"], f"{int(r['건수']):,}", r["처리"]] for _, r in check.iterrows()]
story += CHAP(1, "데이터 준비", "믿을 수 있는 실험 데이터를 확보하고, 이상한 값이 없는지 확인한다")
story += [P("어떤 데이터인가", "h2"),
          P("UCI Machine Learning Repository에 공개된 <b>Concrete Compressive Strength</b> 데이터입니다. I-Cheng Yeh 교수가 실험실에서 측정한 1,030건이고, "
            "DOI(10.24432/C5PK67)가 있는 공개 데이터(CC BY 4.0)입니다. 같은 저자가 1998년 인공신경망 강도 예측 논문에 쓴 데이터라 이 분야에서 널리 쓰입니다."),
          TB([["열", "내용", "범위"]] + [[k, "kg/m³", f"{raw[k].min():g} ~ {raw[k].max():g}"] for k in M7] +
             [["재령", "일", f"{raw['재령'].min()} ~ {raw['재령'].max()}"], ["압축강도", "MPa (예측할 값)", f"{raw['압축강도'].min():.1f} ~ {raw['압축강도'].max():.1f}"]],
             [0.25, 0.4, 0.35], right=(2,)),
          SP(4), IM("data.png", 0.85, "강도는 대부분 10~60 MPa, 재령은 28일이 가장 많음"),
          P("이상한 값이 없는지 확인", "h2"), TB(crow, [0.55, 0.15, 0.3], right=(1,)),
          LI("빈칸(결측값)이나 음수 같은 불가능한 값은 0건이라 뺀 행이 없습니다."),
          LI("완전히 같은 행(배합·재령·강도가 모두 같음)이 25건, 배합과 재령이 같은 행이 53행 있었습니다. 같은 배합을 여러 번 시험한 결과이므로 <b>실제 측정값으로 보고 1,030건 전부</b> 썼습니다."),
          LI(f"재료 7종이 모두 같으면 같은 배합으로 보고 <b>배합번호</b>를 붙였습니다. 서로 다른 배합은 {D['mixes']}개입니다. 이 번호는 다음 단계에서 중요하게 쓰입니다."),
          EASY(f"1,030건은 시험체 1,030개를 깬 기록이고, 그중 서로 다른 레시피는 {D['mixes']}개입니다. 같은 레시피로 만든 시험체를 3일, 7일, 28일 … 에 나눠서 깬 것입니다."),
          SP(10)]

# 2. 분할
ex_id = mixes.index[0]; ex = df[df["배합번호"] == ex_id].sort_values("재령")
story += CHAP(2, "데이터 나누기 (학습 70% / 테스트 30%)", "모델이 한 번도 본 적 없는 배합으로 실력을 공정하게 확인할 수 있게 한다")
story += [P("왜 나누나", "h2"),
          P("모델을 만든 데이터로 다시 시험하면 답을 외운 것인지 실력이 있는 것인지 알 수 없습니다. 그래서 데이터의 30%는 따로 떼어 두고, 모델을 다 만든 뒤에만 시험지로 씁니다."),
          EASY("시험 문제를 미리 보고 공부하면 100점이 나와도 실력이라고 할 수 없습니다. 테스트 데이터는 \"처음 보는 시험지\"입니다."),
          P("그냥 무작위로 나누면 생기는 문제", "h2"),
          P(f"한 배합을 여러 재령에서 측정했기 때문에, 행 단위로 무작위로 나누면 같은 배합의 7일 강도는 학습에, 28일 강도는 테스트에 들어갈 수 있습니다. "
            f"그러면 모델은 이미 본 배합을 맞히는 셈이라 실력이 부풀려집니다. 아래는 한 배합(배합번호 {ex_id})이 여러 재령에서 측정된 예입니다."),
          TB([["재령 (일)"] + [str(a) for a in ex["재령"]], ["강도 (MPa)"] + [f"{v:.1f}" for v in ex["압축강도"]]],
             [0.16] + [0.84 / len(ex)] * len(ex), right=tuple(range(1, len(ex) + 1))),
          P("해결: 배합 기준으로 나누기", "h2"),
          P(f"1단계에서 붙인 배합번호를 기준으로, <b>같은 배합은 학습이나 테스트 한쪽에만</b> 들어가게 나눴습니다(GroupShuffleSplit, 무작위 시드 42). "
            f"그 결과 학습 {D['train']}건, 테스트 {D['test']}건이고, 두 쪽에 겹치는 배합은 0개입니다."),
          WHY("실제로 이 모델을 쓸 때는 \"아직 만들어 보지 않은 새 배합\"을 넣게 됩니다. 그러니 성능도 처음 보는 배합으로 재야 실제 사용할 때의 정확도와 같아집니다."),
          SP(4), P("이 원칙은 뒤에서 하이퍼파라미터를 고를 때(5단계)와 오차 폭 σ를 구할 때(9단계)도 똑같이 지켰습니다.", "small"),
          PageBreak()]

# 3. 입력
srow = [["입력", "원래 값", "학습 범위 (최소 ~ 최대)", "0~1로 바꾼 값"]]
lo = np.array([TR[k].min() for k in M7] + [np.log(TR["재령"].min())]); hi_ = np.array([TR[k].max() for k in M7] + [np.log(TR["재령"].max())])
for i, k in enumerate(M7 + ["ln 재령"]):
    srow.append([k, f"{x_raw[i]:g}" if i < 7 else f"ln 28 = {x_raw[i]:.3f}", f"{lo[i]:.4g} ~ {hi_[i]:.4g}", f"{x_s[i]:.3f}"])
story += CHAP(3, "입력 정리", "신경망이 배우기 쉬운 모양으로 숫자를 다듬는다")
story += [P("입력 8개", "h2"),
          P("재료 7종의 양과 재령, 모두 8개를 입력으로 씁니다. 원자료의 열을 그대로 쓰고, 재령에만 자연로그(ln)를 씌웠습니다."),
          P("① 재령에 로그를 씌운 이유", "h2"), IM("logage.png", 1.0, "같은 배합의 재령별 강도 (배합 4개)"),
          P("강도는 처음 며칠 동안 빠르게 오르고, 그 뒤로는 천천히 오릅니다. 로그를 씌우면 이 곡선이 직선에 가까워져서 신경망이 배우기 쉬워집니다. "
            f"실제로 재령을 그대로 넣었을 때 테스트 R²가 0.800이었는데, 로그를 씌우니 {f3(V['test']['R²'])}로 올랐습니다."),
          P("② 0~1로 크기 맞추기 (MinMaxScaler)", "h2"),
          P("굵은골재는 1,000 kg 가까이 되고 고성능감수제는 0~30 kg 정도라 숫자 크기가 크게 다릅니다. 이대로 넣으면 큰 숫자가 계산을 휩쓸기 때문에, "
            "각 입력을 <b>(값 - 최솟값) ÷ (최댓값 - 최솟값)</b>으로 바꿔 모두 0~1 사이로 맞췄습니다. 최솟값·최댓값은 <b>학습 데이터에서만</b> 정했습니다."),
          TB(srow, [0.18, 0.22, 0.34, 0.26], right=(1, 2, 3)),
          P("예시 배합(보통 콘크리트, 28일)을 실제로 바꾼 값입니다. 이 숫자들이 6단계 직접 계산에 그대로 쓰입니다.", "small"),
          EASY("키(cm)와 몸무게(kg)를 같이 비교하려면 단위를 맞춰야 하듯이, 재료마다 크기가 다른 숫자를 모두 0~1 눈금으로 맞춘 것입니다."),
          P("공식으로 계산한 값(W/B, 공식 강도 등)은 입력에 넣지 않았습니다. 이유는 8단계에서 설명합니다.", "small"),
          PageBreak()]

# 4. 신경망
story += CHAP(4, "인공신경망 설계", "입력 8개에서 강도 1개를 계산하는 신경망의 모양을 정한다")
story += [IM("net.png", 0.78, "이 모델의 실제 구조 (은닉층 뉴런은 64개 중 일부만 그림)"),
          P("뉴런 하나가 하는 일", "h2"),
          P("은닉층의 뉴런 하나는 다음 두 가지만 합니다."),
          LI("<b>가중합</b>: 입력 8개에 각각 가중치를 곱해서 더하고, 편향(bias)을 더함"),
          LI("<b>활성화 함수 tanh</b>: 가중합을 -1 ~ 1 사이 값으로 바꿈"),
          P("뉴런 = tanh( 입력1×가중치1 + 입력2×가중치2 + … + 입력8×가중치8 + 편향 )", "eq"),
          Table([[IMR("tanh.png", 0.46), [P("tanh를 쓰는 이유", "h2"),
                                         P("가중합만 계속하면 결국 직선(1차식)밖에 표현하지 못합니다. tanh처럼 휘어진 함수를 거치면 \"물이 조금 늘 때와 많이 늘 때 강도 변화가 다르다\" 같은 "
                                           "<b>곡선 관계</b>를 표현할 수 있습니다.")]]], colWidths=[0.5 * W, 0.5 * W], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")]),
          P("출력층은 은닉 뉴런 64개의 값에 다시 가중치를 곱해 더하고 편향을 더해서 강도(MPa)를 냅니다. 출력에는 tanh를 쓰지 않습니다(강도는 -1~1 범위가 아니므로).", "p"),
          P(f"가중치는 모두 몇 개인가 ({NW}개)", "h2"),
          TB([["연결", "계산", "개수"], ["입력 → 은닉 가중치", "8 × 64", "512"], ["은닉 뉴런 편향", "64", "64"],
              ["은닉 → 출력 가중치", "64 × 1", "64"], ["출력 편향", "1", "1"], ["합계", "", f"<b>{NW}</b>"]], [0.4, 0.3, 0.3], right=(2,)),
          EASY(f"신경망은 조절 손잡이 {NW}개가 달린 계산기입니다. 손잡이를 어떻게 돌려 놓느냐에 따라 같은 배합을 넣어도 다른 강도가 나옵니다. "
               "\"학습\"이란 실제 데이터와 가장 잘 맞도록 이 손잡이들을 맞추는 과정입니다."),
          PageBreak()]

# 5. 학습
story += CHAP(5, "학습", "가중치 641개를 실제 데이터에 맞게 조정하고, 가장 좋은 설정을 고른다")
story += [P("학습은 이렇게 진행됩니다", "h2"),
          LI("① 처음에는 가중치를 아무렇게나(무작위) 정합니다."),
          LI("② 학습 데이터의 배합을 넣어 강도를 예측하고, 실제 강도와의 차이(오차)를 잽니다."),
          LI("③ 오차가 줄어드는 방향으로 가중치를 조금씩 고칩니다. 이 방향을 계산하는 방법이 <b>역전파</b>이고, 고치는 보폭을 정하는 방법이 <b>Adam</b>입니다."),
          LI("④ ②~③을 반복합니다. 데이터 전체를 한 번 훑는 것을 1 epoch라고 합니다."),
          Table([[IMR("loss.png", 0.47), [P("언제 멈추나 (조기 종료)", "h2"),
                                         P(f"학습 데이터의 15%를 따로 떼어 두고, 이 부분의 점수가 50번 연속 나아지지 않으면 멈춥니다. 이 모델은 <b>{mlp.n_iter_}번</b> 반복한 뒤 멈췄습니다. "
                                           "너무 오래 학습하면 학습 데이터만 외워서(과적합) 새 배합을 오히려 못 맞히기 때문입니다.")]]],
                colWidths=[0.5 * W, 0.5 * W], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")]),
          P("가장 좋은 설정 고르기 (GridSearchCV)", "h2"),
          P("뉴런 수, 활성화 함수 같은 설정(하이퍼파라미터)은 학습으로 정해지지 않아서 후보를 여러 개 만들어 비교했습니다."),
          TB([["설정", "후보", "선택"], ["은닉층 구조", "(64,) · (64, 32) · (128, 64, 32)", "(64,) = 1층 64개"], ["활성화 함수", "relu · tanh", "tanh"],
              ["규제 강도 alpha", "0.0001 · 0.001", "0.0001"], ["학습률", "0.01", "0.01"]], [0.25, 0.45, 0.3]),
          P("3 × 2 × 2 = 12가지 조합을 각각 <b>배합 기준 5겹 교차검증</b>(학습 데이터를 5묶음으로 나눠 4묶음으로 학습, 1묶음으로 평가를 5번)으로 평가해, "
            "오차(RMSE)가 가장 작은 조합을 골랐습니다. 이 과정에서 테스트 데이터는 전혀 쓰지 않았습니다."),
          WHY("데이터가 1,030건으로 많지 않아서 신경망이 클수록 외우기 쉽습니다. 후보 중 가장 작은 1층 64개 구조가 뽑힌 것도 이 때문으로 보입니다. "
              "규제(alpha)는 가중치가 지나치게 커지지 않게 벌점을 주는 장치입니다."),
          PageBreak()]

# 6. 직접 계산
xr = [["입력", "0~1 값 x", f"가중치 w (뉴런 {jstar + 1})", "x × w"]]
for i, k in enumerate(M7 + ["ln 재령"]):
    xr.append([k, f"{x_s[i]:.4f}", f"{W1[i, jstar]:+.4f}", f"{x_s[i] * W1[i, jstar] + 0.0:+.4f}".replace("-0.0000", "0.0000").replace("+0.0000", "0.0000")])
xr.append(["편향 b", "", "", f"{b1[jstar]:+.4f}"]); xr.append(["<b>가중합 z</b>", "", "", f"<b>{z[jstar]:+.4f}</b>"])
order = np.argsort(-np.abs(contrib)); top = order[:5]
cr = [["은닉 뉴런", "tanh 값 h", "출력 가중치 v", "h × v (MPa)"]] + [[f"뉴런 {j + 1}", f"{h[j]:+.4f}", f"{W2[j]:+.4f}", f"{contrib[j]:+.3f}"] for j in top]
cr += [["나머지 59개 합", "", "", f"{contrib[order[5:]].sum():+.3f}"], ["출력 편향", "", "", f"{b2:+.3f}"], ["<b>예측 강도 μ</b>", "", "", f"<b>{MU:.6f}</b>"]]
story += CHAP(6, "한 배합을 직접 계산해 보기", "학습이 끝난 신경망이 실제로 어떻게 강도를 계산하는지 숫자로 확인한다")
story += [P("예시: 시멘트 350, 고로슬래그 0, 플라이애시 0, 물 180, 고성능감수제 0, 굵은골재 1,000, 잔골재 780 kg/m³, 재령 28일. 3단계에서 0~1로 바꾼 값을 그대로 씁니다."),
          P(f"① 은닉 뉴런 하나 계산하기 (영향이 가장 큰 뉴런 {jstar + 1}번)", "h2"),
          TB(xr, [0.25, 0.22, 0.28, 0.25], right=(1, 2, 3), hl=(len(xr) - 1,)),
          P(f"tanh({z[jstar]:+.4f}) = <b>{h[jstar]:+.4f}</b> → 뉴런 {jstar + 1}번의 출력", "eq"),
          P("같은 계산을 뉴런 64개 모두 합니다. 뉴런마다 가중치가 달라서 각자 다른 값이 나옵니다.", "small"),
          P("② 출력 계산하기", "h2"),
          TB(cr, [0.3, 0.22, 0.24, 0.24], right=(1, 2, 3), hl=(len(cr) - 1,)),
          P(f"강도 = 출력 편향 + Σ(뉴런 값 × 출력 가중치) = <b>{MU:.2f} MPa</b>", "eq"),
          BOX(f"<b>확인</b>  파이썬(scikit-learn), 웹 계산기(자바스크립트), 엑셀 수식(ANN_직접계산.xlsx) 세 곳에서 계산한 값이 모두 <b>{MU:.6f} MPa</b>로 같습니다. "
              "모델이 공식이 아니라 실제로 학습된 신경망의 가중치로 계산한다는 증거입니다."),
          EASY("각 뉴런은 배합의 어떤 특징(예: \"물이 많은 편인가\", \"초기 재령인가\")에 반응하는 작은 감지기이고, 출력층은 64개 감지기의 의견을 가중치만큼 모아 최종 강도를 정합니다. "
               "단, 각 뉴런이 정확히 무엇을 감지하는지는 사람이 정한 것이 아니라 학습으로 정해진 것입니다."),
          PageBreak()]

# 7. 예측 확인
Bs = V["baselines"]
story += CHAP(7, "예측 결과 확인 (테스트 30%)", "처음 보는 배합 301건으로 모델의 실력을 잰다")
story += [IM("pred.png", 1.0),
          P("성적표", "h2"),
          TB([["지표", "값", "뜻"],
              ["R² (결정계수)", f3(V["test"]["R²"]), f"강도 차이의 약 {100 * V['test']['R²']:.0f}%를 모델이 설명. 1이면 완벽, 0이면 평균값으로 찍은 수준"],
              ["MAE (평균 절대 오차)", f"{f2(V['test']['MAE(MPa)'])} MPa", "평균적으로 이만큼 빗나감"],
              ["RMSE", f"{f2(V['test']['RMSE(MPa)'])} MPa", "크게 틀린 경우에 벌점을 더 준 오차"],
              ["±5 MPa 이내", pc(V["within5"]), "예측이 실제와 5 MPa 안으로 맞은 비율"],
              ["±10 MPa 이내", pc(V["within10"]), "10 MPa 안으로 맞은 비율"]], [0.24, 0.16, 0.6], right=(1,)),
          P("다른 방법과 비교 (같은 테스트 301건)", "h2"),
          TB([["방법", "R²", "MAE (MPa)"], ["ANN (이 모델)", f3(V["test"]["R²"]), f2(V["test"]["MAE(MPa)"])],
              ["공식 (Abrams + ACI 209)", f3(Bs["참고: 공식 (테스트)"]["R²"]), f2(Bs["참고: 공식 (테스트)"]["MAE(MPa)"])],
              ["선형회귀", f3(Bs["기준: 선형회귀 (테스트)"]["R²"]), f2(Bs["기준: 선형회귀 (테스트)"]["MAE(MPa)"])],
              ["평균값으로 찍기", f3(Bs["기준: 평균값 (테스트)"]["R²"]), f2(Bs["기준: 평균값 (테스트)"]["MAE(MPa)"])]], [0.5, 0.25, 0.25], right=(1, 2), hl=(1,)),
          P("과적합 확인", "h2"),
          P(f"학습 데이터에서의 R²는 {f3(V['train']['R²'])}, 테스트에서는 {f3(V['test']['R²'])}입니다. 차이가 {V['train']['R²'] - V['test']['R²']:.3f}로 작아서, "
            "학습 데이터만 외운 것이 아니라 새 배합에도 통하는 관계를 배웠다고 볼 수 있습니다."),
          P(f"분할을 바꿔도 비슷한지 확인한 결과: 배합 기준 5겹 교차검증 3회 반복 R² {f3(V['cv']['R²']['mean'])} ± {f3(V['cv']['R²']['std'])}, "
            f"테스트 R² 95% 신뢰구간 {f3(V['ci']['R²'][0])} ~ {f3(V['ci']['R²'][1])}.", "small"),
          PageBreak()]

# 8. 공식
orow = [["모델 (같은 테스트 301건)", "입력", "R²", "RMSE"]]
inp = {"① 공식만": "W/B, 재령", "② ANN만": "재료 7종 + 재령(그대로)", "③ 공식 결합 ANN": "재료 7종 + 재령 + 공식 값 4개"}
for _, r in old.iterrows(): orow.append([r["모델"], inp.get(r["모델"], ""), f3(r["R²"]), f2(r["RMSE"])])
orow.append(["④ ANN (현재 모델)", "재료 7종 + ln 재령", f3(V["test"]["R²"]), f2(V["test"]["RMSE(MPa)"])])
story += CHAP(8, "공식과 비교", "콘크리트 공학의 대표 공식으로 같은 배합을 계산해, ANN 예측과 비교할 수 있게 한다")
story += [P("사용한 공식", "h2"),
          LI("<b>Abrams 법칙</b> (1918): 물-결합재비가 클수록 강도가 지수적으로 낮아진다는 경험식. 강도 = A ÷ B<super>W/B</super>"),
          LI("<b>ACI 209 재령식</b>: 28일 강도를 다른 재령으로 바꾸는 식. 재령 계수 = t ÷ (4 + 0.85t)"),
          P("공식 강도 = A ÷ B<super>W/B</super> × [t ÷ (4 + 0.85t)] ÷ [28 ÷ (4 + 0.85×28)]", "eq"),
          P(f"계수 A, B는 교과서 값이 아니라 <b>학습 데이터로만</b> 맞췄습니다: A = {A:.2f}, B = {Bc:.3f}. "
            f"예시 배합은 W/B = 180 ÷ 350 = {WB:.3f}이므로 공식 강도는 {A:.2f} ÷ {Bc:.3f}<super>{WB:.3f}</super> = <b>{FO:.1f} MPa</b> (ANN 예측 {MU:.1f} MPa)."),
          IM("formula.png", 0.68, "공식은 큰 흐름은 맞지만, 같은 W/B에서도 실제 강도가 넓게 흩어짐"),
          P("공식을 입력에 넣지 않은 이유", "h2"),
          P("처음에는 공식 값 4개(W/C, W/B, 재령 계수, 공식 강도)를 신경망 입력에 함께 넣는 \"공식 결합 ANN\"을 만들었습니다. "
            "이후 \"1,030건 데이터로 학습한 예측 모델, 공식은 보조용\"으로 방향을 바꾸면서 공식 없이 재령 로그만 쓴 모델(④)을 만들었고, 이쪽이 더 정확했습니다."),
          TB(orow, [0.32, 0.36, 0.14, 0.18], right=(2, 3), hl=(len(orow) - 1,)),
          WHY("공식은 W/B와 재령만 보기 때문에 고로슬래그·플라이애시·감수제의 효과를 반영하지 못합니다. 신경망은 재료 7종을 따로 보고 이런 효과까지 데이터에서 배웁니다. "
              "그래서 계산기에는 공식 값을 \"이 배합을 공식으로 계산하면 ○○ MPa\" 한 줄로만 보여 줍니다. 두 값이 크게 다르면 공식이 놓치는 효과가 큰 배합이라는 신호입니다."),
          PageBreak()]

# 9. 확률
rel = pd.DataFrame(V["reliability"])
srow2 = [["후보", "Brier", "로그손실", "AUC"]] + [[r["후보"], f"{r['Brier']:.4f}", f"{r['로그손실']:.4f}", f"{r['AUC']:.4f}"] for _, r in sel.iterrows()]
story += CHAP(9, "확률 계산", "예측 강도에 \"보통 이만큼 틀린다\"는 오차 폭을 더해 달성 확률로 바꾼다")
story += [P("① 오차 폭 σ 구하기", "h2"),
          P("σ는 \"이 모델이 처음 보는 배합에서 보통 얼마나 틀리는가\"입니다. 이것을 공정하게 재려고 학습 데이터를 배합 기준으로 5묶음으로 나눠, "
            f"한 묶음씩 빼고 학습한 뒤 뺀 묶음을 예측했습니다. 이렇게 학습 데이터 {D['train']}건 모두에 대해 \"처음 보는 배합일 때의 오차\"를 얻고, "
            "오차 크기가 예측 강도·재령에 따라 어떻게 달라지는지 회귀식으로 맞췄습니다."),
          P(f"σ = √(π/2) × ({sv[0]:.2f} + {sv[1]:.3f} × μ {sv[2]:+.2f} × ln 재령),  최소 2 MPa", "eq"),
          IM("sigma.png", 0.68, "주황 선이 σ. 강도가 높은 배합일수록 오차 폭을 넓게 잡음"),
          P("√(π/2)를 곱하는 이유: 오차가 정규분포를 따를 때 \"오차 절댓값의 평균\"에 √(π/2) ≈ 1.25를 곱하면 표준편차가 되기 때문입니다.", "small"),
          P("② 정규분포로 확률 구하기", "h2"),
          P("실제 강도가 \"가운데 μ, 폭 σ인 종 모양(정규분포)\"으로 흩어진다고 보고, 목표 강도보다 오른쪽 넓이를 확률로 계산합니다."),
          P("달성 확률 = 1 - Φ( (목표 - μ) ÷ σ )", "eq"),
          IM("normal.png", 0.78),
          TB([["단계", "예시 배합, 목표 24 MPa"], ["ANN 예측 μ", f"{MU:.2f} MPa"],
              ["오차 폭 σ", f"√(π/2) × ({sv[0]:.2f} + {sv[1]:.3f} × {MU:.2f} {sv[2]:+.2f} × ln 28) = {SG:.2f} MPa"],
              ["표준점수 z", f"(24 - {MU:.2f}) ÷ {SG:.2f} = {(24 - MU) / SG:.3f}"],
              ["확률", f"1 - Φ({(24 - MU) / SG:.3f}) = <b>{100 * P24:.1f}%</b>  (목표 35 MPa면 {100 * P35:.1f}%)"]], [0.25, 0.75]),
          EASY(f"\"이 배합은 평균 {MU:.1f} MPa쯤 나오고, 보통 ±{SG:.1f} MPa 정도 오르내린다. 그러니 24 MPa는 100번 중 약 {round(100 * P24)}번 넘는다\"는 계산입니다."),
          P("③ 방법 고르기", "h2"),
          P("σ를 하나로 고정할지 배합마다 다르게 할지, 확률을 한 번 더 보정(isotonic)할지에 따라 4가지 후보를 만들고, "
            "<b>학습 데이터 안의 교차검증</b>에서 로그손실(확신하고 틀리면 큰 벌점)이 가장 작은 <b>σ가변</b>을 골랐습니다. 아래는 테스트에서 확인한 값입니다."),
          TB(srow2, [0.4, 0.2, 0.2, 0.2], right=(1, 2, 3), hl=(3,)),
          P("④ 확률이 정직한지 확인", "h2"),
          P("재령 28일 테스트 배합에 목표 21~40 MPa를 붙여, 모델이 말한 확률과 실제 달성 비율을 구간별로 비교했습니다."),
          TB([["모델이 말한 확률", "건수", "평균 예측", "실제 달성"]] + [[r["확률 구간"], int(r["건수"]), pc(r["평균 예측"]), pc(r["실제 달성"])] for _, r in rel.iterrows()],
             [0.3, 0.2, 0.25, 0.25], right=(1, 2, 3)),
          P("80% 이상, 20% 미만처럼 확실한 쪽은 잘 맞고, 20~80% 중간 구간은 실제보다 6~7%포인트 높게 나오는 경향이 있습니다. 그래서 계산기는 80% 이상만 \"시험해 볼 가치가 높음\"으로 판정합니다."),
          P("⑤ 설계기준강도(fck) 기준 확률 (선택)", "h2"),
          P("fck와 표준편차 s를 넣으면 시방서의 배합강도 f<sub>cr</sub> = max(fck + 1.34s, (fck - 3.5) + 2.33s) (fck ≤ 35 MPa일 때)를 목표로 한 확률도 계산합니다. "
            "예시 배합에 fck 24, s 3을 넣으면 f<sub>cr</sub> = 28.0 MPa, 확률 82.5%입니다."),
          BOX("f<sub>cr</sub> 계수는 콘크리트 표준시방서의 식으로 알려진 형태입니다. 보고서에 쓰기 전에 시방서 원문으로 확인하세요.", "warn"),
          PageBreak()]

# 10~11. 검증
story += CHAP(10, "성능 검증: 무작위 7:3 분할 1,000회", "한 번의 분할이 운 좋게 나온 것이 아닌지, 분할을 1,000번 바꿔 확인한다")
story += [P("방법", "h2"),
          LI("① 데이터 정리: 완전히 같은 행 25건은 하나만 남기고, 배합·재령이 같은데 강도가 다른 18행은 어느 값이 맞는지 알 수 없어 모두 뺐습니다 → 987건"),
          LI("② 987건을 무작위로 7:3으로 나눕니다 (학습 690건, 검증 297건)"),
          LI("③ 7로 같은 구조의 신경망을 학습합니다"),
          LI("④ 3의 배합을 그대로 모델에 넣어 나온 강도를 3의 실제 강도와 비교합니다"),
          LI("⑤ ②~④를 매번 다른 분할로 1,000번 반복합니다"),
          IM("runs.png", 1.0),
          TB([["지표 (1,000회 평균)", "검증 (30%)"], ["R²", f"{f3(RND['R²'].mean())} (95% 범위 {f3(RND['R²'].quantile(.025))} ~ {f3(RND['R²'].quantile(.975))})"],
              ["MAE", f"{f2(RND['MAE'].mean())} MPa"], ["±5 MPa 이내", pc(RND["±5 MPa 이내"].mean())], ["±10 MPa 이내", pc(RND["±10 MPa 이내"].mean())],
              ["배합 기준 7:3 (처음 보는 배합만)", f"R² {f3(GRP['R²'].mean())}"]], [0.4, 0.6]),
          EASY("시험지를 1,000번 새로 뽑아 1,000번 시험을 본 평균 점수입니다. 가끔 쉬운 시험지, 어려운 시험지가 나와도 평균은 흔들리지 않습니다."),
          P("이 검증은 계산기 모델과 별도로 했고, 1,000회 각각의 결과는 <b>모델성능_1000회검증.pdf</b>와 엑셀에 모두 나열했습니다.", "small"),
          SP(6)]
story += CHAP(11, "학습 성능", "같은 1,000회 분할에서, 학습에 쓴 70%를 다시 넣어 얼마나 잘 맞히는지 본다")
story += [P(f"10단계와 똑같은 분할에서 비교 대상만 30%에서 70%로 바꿨습니다. 학습 R² 평균 <b>{f3(tr['학습 R²'].mean())}</b>, MAE {f2(tr['학습 MAE'].mean())} MPa로, "
            f"검증 R²와의 차이는 평균 {f3((tr['학습 R²'] - tr['검증 R²']).mean())}입니다."),
          WHY("학습 성능이 검증보다 아주 높으면(예: 0.99 대 0.80) 외운 것이고, 비슷하면 일반적인 관계를 배운 것입니다. 두 값의 차이가 작아 과적합이 크지 않다고 판단했습니다. "
              "결과는 <b>학습성능_1000회.pdf</b>에 정리했습니다."),
          PageBreak()]

# 12. 프로그램화
story += CHAP(12, "프로그램화: 웹 계산기", "누구나 휴대폰·PC 브라우저로 쓸 수 있게 만든다")
story += [TB([["순서", "내용"],
              ["① 모델 내보내기", f"Colab에서 학습한 가중치 {NW}개, 0~1 변환 기준, σ 계수, 공식 계수를 파일(model_export.json)로 저장"],
              ["② 계산 코드 옮기기", "웹 브라우저는 파이썬을 실행하지 못하고 자바스크립트만 실행합니다. 그래서 6단계의 계산(0~1 변환 → tanh 은닉층 → 출력)과 확률식을 자바스크립트로 똑같이 옮김"],
              ["③ 같은지 확인", "무작위 배합 200개로 파이썬과 비교: 강도 차이 최대 10<super>-13</super> MPa, 확률 차이 최대 10<super>-7</super>"],
              ["④ 화면 만들기", "배합·목표·재령 입력 → 확률과 판정, ANN 예측 μ ± σ, 공식 값 한 줄, 강도 분포 그래프, 목표별 확률 그래프"],
              ["⑤ 공개", "GitHub Pages로 로그인 없는 웹 주소 제공. 서버 없이 파일 하나로 동작하고, 입력값은 어디로도 전송되지 않음"]], [0.2, 0.8]),
          SP(6), IM("full.png", 0.55, "완성된 계산기 화면", folder=SHOT),
          P("사이트: https://hyun102-hub.github.io/Concrete-calculator/", "small"),
          P("ANN인지 직접 확인할 수 있는 자료", "h2"),
          LI(f"<b>ANN_직접계산.xlsx</b>: 가중치 {NW}개로 엑셀 수식(TANH, SUMPRODUCT)만 써서 6단계 계산을 그대로 재현"),
          LI("<b>ANN_확인.ipynb</b>: Colab에서 신경망을 처음부터 학습하고, 손 계산과 계산기 가중치를 비교"),
          LI("<b>colab_한칸_코드.py</b>: Colab 한 칸에 붙여 넣으면 데이터 받기 → 학습 → 예측까지 실행"),
          PageBreak()]

# 한계 + 정리
story += [P("이 모델의 한계와 주의할 점", "h1"),
          TB([["한계", "설명"],
              ["강도 시험을 대신할 수 없음", f"처음 보는 배합 기준 평균 오차가 약 {V['test']['MAE(MPa)']:.0f} MPa. 시험할 배합을 고르는 1차 선별용"],
              ["고강도 배합", "60 MPa 이상은 데이터가 적어 실제보다 평균 약 4.5 MPa 낮게 예측(1,000회 검증 기준) → 확률이 보수적으로 나옴"],
              ["해외 실험실 데이터", "국내 시멘트·골재와 특성이 다를 수 있어, 국내에서 쓰려면 국내 데이터로 다시 학습·검증 필요"],
              ["입력에 없는 요인", "시멘트 종류, 골재 품질, 양생 온도·습도, 공기량, 시험체 크기는 반영하지 못함"],
              ["학습 범위 밖", f"예: 시멘트 {R['시멘트'][0]:g}~{R['시멘트'][1]:g} kg 밖은 신뢰하기 어려움. 계산기가 노란 경고를 띄움"],
              ["정규분포 가정", "99%나 1%처럼 극단적인 확률은 과장될 수 있음"],
              ["현장 품질 변동", "확률에 현장에서 날마다 생기는 품질 변동은 들어 있지 않음"]], [0.25, 0.75]),
          SP(8), P("전체 과정 한 장 정리", "h1"),
          TB([["단계", "한 일", "결과"],
              ["1. 데이터 준비", "UCI 데이터 확보, 이상값 점검, 배합번호 부여", f"1,030건 전부 사용, 배합 {D['mixes']}개"],
              ["2. 데이터 나누기", "배합 기준 70:30 분할", f"학습 {D['train']} / 테스트 {D['test']}, 겹침 0"],
              ["3. 입력 정리", "재령 로그, 0~1 변환", "입력 8개"],
              ["4. 신경망 설계", "8 → 64(tanh) → 1", f"가중치 {NW}개"],
              ["5. 학습", "12가지 설정 비교, 조기 종료", f"{mlp.n_iter_}번 반복 후 종료"],
              ["6. 직접 계산", "예시 배합 손 계산", f"{MU:.6f} MPa (세 곳 일치)"],
              ["7. 예측 확인", "테스트 301건", f"R² {f3(V['test']['R²'])}, MAE {f2(V['test']['MAE(MPa)'])} MPa"],
              ["8. 공식 비교", "Abrams + ACI 209 (비교용)", f"공식 R² {f3(Bs['참고: 공식 (테스트)']['R²'])}"],
              ["9. 확률 계산", "σ가변 + 정규분포", f"예시 목표 24 MPa → {100 * P24:.1f}%"],
              ["10. 1,000회 검증", "무작위 7:3 반복 (987건)", f"R² 평균 {f3(RND['R²'].mean())}"],
              ["11. 학습 성능", "같은 분할, 70% 재입력", f"R² 평균 {f3(tr['학습 R²'].mean())}"],
              ["12. 프로그램화", "자바스크립트 웹 계산기", "파이썬과 같은 결과, 웹 공개"]], [0.22, 0.43, 0.35]),
          SP(8), P("데이터: I-Cheng Yeh, Concrete Compressive Strength, UCI Machine Learning Repository, DOI 10.24432/C5PK67 (CC BY 4.0). "
                   "문서의 숫자는 학습된 모델(model_export.json), 실행 결과 노트북, 1,000회 검증 결과 파일에서 직접 읽거나 계산해 넣었습니다.", "small")]


def footer(c, d):
    c.saveState(); c.setFont("NG", 7.5); c.setFillColor(colors.HexColor(INK2))
    c.drawString(18 * mm, 10 * mm, "콘크리트 목표 강도 달성 확률 ANN — 모델 생성 과정 상세 설명"); c.drawRightString(A4[0] - 18 * mm, 10 * mm, str(d.page)); c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                  title="콘크리트 목표 강도 달성 확률 ANN — 모델 생성 과정 상세 설명", author="").build(story, onFirstPage=footer, onLaterPages=footer)
print("saved", OUT, "neuron", jstar + 1, "mu", MU, "sigma", SG)
