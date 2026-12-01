"""학습 성능 보고서 PDF + 엑셀: 1,000회 무작위 7:3 분할마다 학습용 70%를 다시 넣은 예측 vs 70%의 실제 강도
python3 build_train_pdf.py <출력 PDF> <출력 XLSX>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import koreanize_matplotlib
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

H = Path(__file__).resolve().parent
OUT, XLSX = Path(sys.argv[1]), Path(sys.argv[2])
FIG = H / "_figs"; FIG.mkdir(exist_ok=True)
R = pd.read_csv(H / "train_runs.csv").sort_values("회차").reset_index(drop=True)
dc = pd.read_csv(H / "validation_data_987.csv")
pr = pd.read_parquet(H / "train_predictions.parquet"); pr["예측"] = pr["예측"].astype(float)
pr = pr.join(dc, on="행"); pr["오차"] = pr["예측"] - pr["압축강도"]; pr["절대오차"] = pr["오차"].abs()
N = len(R); assert N == 1000
FD = Path(koreanize_matplotlib.__file__).parent / "fonts"
pdfmetrics.registerFont(TTFont("NG", str(FD / "NanumGothic.ttf"))); pdfmetrics.registerFont(TTFont("NGB", str(FD / "NanumGothicBold.ttf")))
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, INK, INK2, LINE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d8d4"
q = lambda s, p: float(s.quantile(p))
f3 = lambda v: f"{v:.3f}"; f2 = lambda v: f"{v:.2f}"; pc = lambda v: f"{100 * v:.1f}%"


def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(LINE)
    ax.tick_params(colors=INK2, labelsize=8.5); ax.grid(axis="y", color=LINE, lw=0.6); ax.set_axisbelow(True)


# 그림 1: 학습 R² vs 검증 R² 분포
fig, ax = plt.subplots(figsize=(7.4, 2.5), dpi=200)
bins = np.linspace(min(R["학습 R²"].min(), R["검증 R²"].min()), max(R["학습 R²"].max(), R["검증 R²"].max()), 50)
ax.hist(R["학습 R²"], bins=bins, color=BLUE, alpha=0.65, label="학습 데이터 70% (이번 결과)", edgecolor="white", linewidth=0.4)
ax.hist(R["검증 R²"], bins=bins, color=ORANGE, alpha=0.65, label="검증 데이터 30% (지난 결과)", edgecolor="white", linewidth=0.4)
ax.set_xlabel("R² (회차별)", fontsize=9, color=INK2); ax.set_ylabel("회차 수", fontsize=9, color=INK2); ax.legend(fontsize=8, frameon=False); style(ax)
plt.tight_layout(); fig.savefig(FIG / "t_r2.png"); plt.close(fig)

# 그림 2: 회차별 학습 R² vs 검증 R² 산점도
fig, ax = plt.subplots(figsize=(3.6, 3.4), dpi=200)
lo = min(R["학습 R²"].min(), R["검증 R²"].min()) - 0.01
ax.scatter(R["학습 R²"], R["검증 R²"], s=6, color=BLUE, alpha=0.5, linewidths=0); ax.plot([lo, 1], [lo, 1], color=INK, lw=0.8)
ax.set_xlim(lo, 1); ax.set_ylim(lo, 1); ax.set_xlabel("학습 R²", fontsize=9, color=INK2); ax.set_ylabel("검증 R²", fontsize=9, color=INK2)
style(ax); ax.grid(axis="x", color=LINE, lw=0.6)
plt.tight_layout(); fig.savefig(FIG / "t_sc.png"); plt.close(fig)

# 그림 3: 대표 회차(학습 R² 중앙값) 학습 데이터 예측 vs 실제
med = R.iloc[(R["학습 R²"] - R["학습 R²"].median()).abs().idxmin()]
g = pr[pr["회차"] == int(med["회차"])]
fig, ax = plt.subplots(figsize=(3.6, 3.4), dpi=200)
ax.fill_between([0, 90], [-5, 85], [5, 95], color=BLUE, alpha=0.10, lw=0)
ax.scatter(g["압축강도"], g["예측"], s=7, color=BLUE, alpha=0.7, linewidths=0); ax.plot([0, 90], [0, 90], color=INK, lw=0.8)
ax.set_xlim(0, 90); ax.set_ylim(0, 90); ax.set_xlabel("실제 강도 (MPa)", fontsize=9, color=INK2); ax.set_ylabel("ANN 예측 (MPa)", fontsize=9, color=INK2)
ax.text(3, 84, f"{int(med['회차'])}회차 학습 데이터 {len(g)}건\n학습 R² {med['학습 R²']:.3f} · 띠 = ±5 MPa", fontsize=7.5, color=INK, va="top"); style(ax); ax.grid(axis="x", color=LINE, lw=0.6)
plt.tight_layout(); fig.savefig(FIG / "t_rep.png"); plt.close(fig)
r2chk = 1 - ((g["예측"] - g["압축강도"]) ** 2).sum() / ((g["압축강도"] - g["압축강도"].mean()) ** 2).sum()
assert abs(r2chk - med["학습 R²"]) < 1e-5, (r2chk, med["학습 R²"])

ST = {
    "title": ParagraphStyle("t", fontName="NGB", fontSize=20, leading=27, textColor=INK),
    "sub": ParagraphStyle("s", fontName="NG", fontSize=10.5, leading=16, textColor=INK2),
    "h1": ParagraphStyle("h1", fontName="NGB", fontSize=14, leading=20, textColor=INK, spaceBefore=8, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="NGB", fontSize=11, leading=16, textColor=BLUE, spaceBefore=8, spaceAfter=4),
    "p": ParagraphStyle("p", fontName="NG", fontSize=9.6, leading=15.5, textColor=INK, spaceAfter=4),
    "li": ParagraphStyle("li", fontName="NG", fontSize=9.6, leading=15, textColor=INK, leftIndent=11, firstLineIndent=-8, spaceAfter=2),
    "small": ParagraphStyle("sm", fontName="NG", fontSize=8.2, leading=12, textColor=INK2, spaceAfter=3),
    "cell": ParagraphStyle("c", fontName="NG", fontSize=8.4, leading=11.5, textColor=INK),
    "cellb": ParagraphStyle("cb", fontName="NGB", fontSize=8.4, leading=11.5, textColor=INK),
    "big": ParagraphStyle("big", fontName="NGB", fontSize=19, leading=23, textColor=BLUE, alignment=TA_CENTER),
    "bigo": ParagraphStyle("bigo", fontName="NGB", fontSize=19, leading=23, textColor=ORANGE, alignment=TA_CENTER),
    "bigl": ParagraphStyle("bigl", fontName="NG", fontSize=8.3, leading=11, textColor=INK2, alignment=TA_CENTER),
    "box": ParagraphStyle("bx", fontName="NG", fontSize=9.6, leading=15.5, textColor=INK),
}
W = A4[0] - 36 * mm
P = lambda t, s="p": Paragraph(t, ST[s]); LI = lambda t: Paragraph("• " + t, ST["li"])
IM = lambda n, frac, hw: Image(str(FIG / n), width=W * frac, height=W * frac * hw)


def T(rows, widths, right=(), hl=None):
    data = [[Paragraph(str(v), ST["cellb"] if i == 0 else ST["cell"]) for v in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7f0f4")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2)]
    st += [("ALIGN", (c, 1), (c, -1), "RIGHT") for c in right]
    if hl: st += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#eef6ee")) for r in hl]
    t.setStyle(TableStyle(st)); return t


def BOX(html):
    t = Table([[Paragraph(html, ST["box"])]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#e7f0f4")), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(BLUE)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


MET = [("R²", f3), ("MAE", f2), ("RMSE", f2), ("±5 MPa 이내", pc), ("±10 MPa 이내", pc), ("상대오차 중앙값", pc), ("평균 편향", f2)]
LAB = {"R²": "R²", "MAE": "MAE (MPa)", "RMSE": "RMSE (MPa)", "±5 MPa 이내": "±5 MPa 이내", "±10 MPa 이내": "±10 MPa 이내", "상대오차 중앙값": "상대오차 중앙값", "평균 편향": "평균 편향 (MPa)"}
gap = R["학습 R²"] - R["검증 R²"]
ae = pr["절대오차"]

story = [P("콘크리트 강도 ANN 학습 성능", "title"), P(f"무작위 7:3 분할 {N:,}회 · 학습 데이터 70%를 다시 넣어 실제 강도와 비교 · 학습 예측 {len(pr):,}건", "sub"), Spacer(1, 12)]
tiles = Table([[P(f3(R["학습 R²"].mean()), "big"), P(f"{f2(R['학습 MAE'].mean())} MPa", "big"), P(pc(R["학습 ±5 MPa 이내"].mean()), "big"), P(f3(gap.mean()), "bigo")],
               [P("학습 R² 평균", "bigl"), P("학습 평균 오차 (MAE)", "bigl"), P("학습 예측이 실제 ±5 MPa 안", "bigl"), P("학습 R² - 검증 R² (평균)", "bigl")]], colWidths=[W / 4] * 4)
tiles.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(LINE)), ("LINEAFTER", (0, 0), (2, -1), 0.5, colors.HexColor(LINE)),
                           ("TOPPADDING", (0, 0), (-1, 0), 9), ("BOTTOMPADDING", (0, 1), (-1, 1), 9)]))
story += [tiles, Spacer(1, 10),
          BOX(f"<b>학습 성능 요약</b><br/>{len(dc):,}건을 무작위로 7:3으로 나눠 학습용 70%로 ANN을 학습한 뒤, 같은 70%의 입력값을 다시 넣어 나온 예측을 70%의 실제 강도와 비교했다. "
              f"{N:,}회 평균 학습 R²는 <b>{f3(R['학습 R²'].mean())}</b>, 평균 오차는 <b>{f2(R['학습 MAE'].mean())} MPa</b>로, 같은 회차의 검증 데이터(30%) 결과 "
              f"R² {f3(R['검증 R²'].mean())}, 평균 오차 {f2(R['검증 MAE'].mean())} MPa보다 조금 좋았다. 학습과 검증의 R² 차이는 평균 <b>{f3(gap.mean())}</b>로 작아, "
              "모델이 학습 데이터를 외우지 않고 일반적인 관계를 배웠다고 볼 수 있다. 회차별 결과 1,000개는 부록에 모두 나열했다."),
          P("방법", "h2"),
          T([["순서", "내용"],
             ["① 데이터", f"UCI 1,030건 → 완전 중복 25건·배합·재령이 같은데 강도가 다른 18행 제외 → {len(dc):,}건 (검증 때와 같음)"],
             ["② 7:3 분할", f"무작위로 학습용 70%({int(R['학습 건수'].iloc[0])}건)와 검증용 30%({int(R['검증 건수'].iloc[0])}건). 회차 번호가 같으면 검증 때와 같은 분할"],
             ["③ 학습", "학습용 70%로 ANN 학습 (입력 = 재료 7종 + 재령(로그 변환), 은닉층 뉴런 64개, tanh, 계산기 모델과 같은 구조)"],
             ["④ 학습 성능", "<b>학습용 70%의 입력값(재료 7종 + 재령)을 그대로 다시 모델에 넣어 나온 예측 강도를 70%의 실제 강도와 비교</b>"],
             ["⑤ 반복", f"②~④를 {N:,}번 반복. 비교를 위해 같은 회차의 검증용 30% 결과도 함께 기록"]], [0.15, 0.85]),
          P("입력변수는 재료 7종(시멘트, 고로슬래그, 플라이애시, 물, 고성능감수제, 굵은골재, 잔골재)과 재령 1개를 합한 8개입니다.", "small")]

rows = [["지표", "평균", "중앙값", "표준편차", "95% 범위", "최소 ~ 최대"]]
for m, fmt in MET:
    s = R[f"학습 {m}"]
    rows.append([LAB[m], f"<b>{fmt(s.mean())}</b>", fmt(s.median()), fmt(s.std()), f"{fmt(q(s, .025))} ~ {fmt(q(s, .975))}", f"{fmt(s.min())} ~ {fmt(s.max())}"])
story += [Spacer(1, 6), P(f"1. 학습 성능 ({N:,}회 분포)", "h1"), T(rows, [0.2, 0.12, 0.12, 0.12, 0.22, 0.22], hl=[1]),
          P("95% 범위 = 1,000회 결과를 크기순으로 놓았을 때 가운데 95%. 표준편차는 회차마다 학습 성능이 얼마나 달라지는지.", "small")]

cmp = [["지표", "학습 데이터 70% (이번)", "검증 데이터 30% (지난번)", "차이 (학습 - 검증)"]]
for m, fmt in MET:
    a, b = R[f"학습 {m}"].mean(), R[f"검증 {m}"].mean()
    cmp.append([LAB[m], f"<b>{fmt(a)}</b>", fmt(b), (f"{a - b:+.3f}" if m == "R²" else f"{a - b:+.2f}" if fmt is f2 else f"{100 * (a - b):+.1f}%p")])
story += [KeepTogether([P("2. 학습 데이터 vs 검증 데이터 (같은 1,000회)", "h1"), T(cmp, [0.22, 0.26, 0.26, 0.26], right=(1, 2, 3), hl=[1])]),
          IM("t_r2.png", 1.0, 2.5 / 7.4),
          Table([[IM("t_sc.png", 0.47, 3.4 / 3.6),
                  [P("회차별 학습 R²(가로)와 검증 R²(세로)입니다. 점 하나가 회차 하나이고, 대각선 아래에 있으면 학습 성능이 검증보다 높은 회차입니다."),
                   LI(f"학습 R²가 검증 R²보다 높은 회차: <b>{int((gap > 0).sum())}회</b> / {N:,}회"),
                   LI(f"차이(학습 - 검증) 평균 {f3(gap.mean())}, 95% 범위 {f3(q(gap, .025))} ~ {f3(q(gap, .975))}"),
                   LI(f"차이가 0.10 이상인 회차: {int((gap >= 0.10).sum())}회"),
                   LI(f"학습이 끝난 반복 횟수(epoch) 평균 {R['반복 학습 횟수(epoch)'].mean():.0f}회 (조기 종료)")]]],
                colWidths=[0.5 * W, 0.5 * W], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")])]


def seg(col, bins_, labels):
    c = pd.cut(pr[col], bins_, labels=labels)
    out = []
    for k, gg in pr.groupby(c, observed=True):
        out.append([str(k), f"{len(gg):,}", f2(gg["절대오차"].mean()), f2(np.sqrt((gg["오차"] ** 2).mean())), f"{gg['오차'].mean():+.2f}", pc((gg["절대오차"] <= 5).mean())])
    return out


SH = ["구간", "학습 예측 건수", "MAE", "RMSE", "평균 편향", "±5 MPa 이내"]
story += [P(f"3. 학습 데이터 예측 오차 (학습 예측 {len(pr):,}건)", "h1"),
          Table([[IM("t_rep.png", 0.47, 3.4 / 3.6),
                  [P(f"학습 R²가 중앙값에 가장 가까운 <b>{int(med['회차'])}회차</b>의 학습 데이터 {len(g)}건: 학습한 배합을 다시 넣었을 때 예측(세로)과 실제(가로)입니다."),
                   LI(f"이 회차 학습 R² {med['학습 R²']:.3f}, MAE {med['학습 MAE']:.2f} MPa"),
                   LI(f"1,000회 전체 학습 예측의 오차 중앙값 <b>{ae.median():.2f} MPa</b>, 90% 지점 {q(ae, .9):.2f} MPa"),
                   LI(f"±3 / ±5 / ±10 MPa 이내: {pc((ae <= 3).mean())} / {pc((ae <= 5).mean())} / {pc((ae <= 10).mean())}"),
                   LI("학습한 데이터인데도 오차가 0이 아닌 이유: 규제와 조기 종료로 데이터를 외우지 않게 학습했고, 같은 배합 조건이라도 시험값 자체에 편차가 있기 때문")]]],
                colWidths=[0.5 * W, 0.5 * W], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")]),
          KeepTogether([P("강도 구간별 (학습 데이터)", "h2"),
                        T([SH] + seg("압축강도", [0, 20, 40, 60, 90], ["20 MPa 이하", "20~40 MPa", "40~60 MPa", "60 MPa 이상"]), [0.2, 0.16, 0.14, 0.14, 0.16, 0.2], right=(1, 2, 3, 4, 5))]),
          KeepTogether([P("재령 구간별 (학습 데이터)", "h2"),
                        T([SH] + seg("재령", [0, 7, 14, 28, 56, 100, 365], ["1~7일", "14일", "28일", "56일", "90~100일", "120~365일"]), [0.2, 0.16, 0.14, 0.14, 0.16, 0.2], right=(1, 2, 3, 4, 5))])]

hi60 = pr[pr["압축강도"] > 60]
story += [KeepTogether([P("4. 학습 성능 정리", "h1"),
          T([["관점", "결과", "판단"],
             ["학습 정확도", f"학습 R² 평균 {f3(R['학습 R²'].mean())}, MAE {f2(R['학습 MAE'].mean())} MPa", "학습 데이터의 강도 차이를 잘 재현"],
             ["안정성", f"학습 R² 표준편차 {f3(R['학습 R²'].std())}, 95% 범위 {f3(q(R['학습 R²'], .025))}~{f3(q(R['학습 R²'], .975))}", "어떤 70%로 학습해도 비슷하게 학습됨"],
             ["학습 vs 검증", f"R² 차이 평균 {f3(gap.mean())} (학습 {f3(R['학습 R²'].mean())} / 검증 {f3(R['검증 R²'].mean())})", "차이가 작아 과적합(외우기)이 크지 않음"],
             ["치우침", f"학습 평균 편향 {R['학습 평균 편향'].mean():+.2f} MPa", "한쪽으로 치우치지 않음"],
             ["약점", f"60 MPa 이상: 학습 데이터에서도 MAE {f2(hi60['절대오차'].mean())} MPa, 평균 편향 {hi60['오차'].mean():+.2f} MPa", "고강도는 학습 데이터에서도 낮게 예측 (데이터 부족)"]], [0.16, 0.5, 0.34])]),
          Spacer(1, 8),
          BOX(f"<b>발표용 한 문장</b><br/>학습용 70% 데이터를 다시 넣어 비교한 학습 성능은 R² {f3(R['학습 R²'].mean())}, 평균 오차 {f2(R['학습 MAE'].mean())} MPa였고, "
              f"검증용 30%의 R² {f3(R['검증 R²'].mean())}과 차이가 {f3(gap.mean())}에 불과해 모델이 학습 데이터를 외우지 않고 일반화된 관계를 학습했음을 확인했다."),
          Spacer(1, 6), P("참고할 점", "h2"),
          LI("학습 데이터 70% 가운데 15%는 학습 중 '언제 멈출지'(조기 종료)를 정하는 데 쓰였고, 가중치를 맞추는 데는 나머지 85%가 쓰였습니다. 이 보고서의 학습 성능은 70% 전체 기준입니다."),
          LI("학습 성능은 '배운 것을 얼마나 잘 재현하는가'이고, 새 배합에 대한 실력은 검증 성능(30%)이 보여 줍니다. 두 값이 비슷할수록 바람직합니다."),
          Spacer(1, 4), P("데이터: I-Cheng Yeh, Concrete Compressive Strength, UCI Machine Learning Repository, DOI 10.24432/C5PK67 (CC BY 4.0). 재현: src/validation/run_train_perf.py", "small")]

# 부록
story.append(PageBreak())
ext = {int(R.loc[R["학습 R²"].idxmin(), "회차"]), int(R.loc[R["학습 R²"].idxmax(), "회차"])}
story += [P(f"부록. {N:,}회 회차별 학습 성능", "h1"),
          P(f"각 회차: 학습용 70%({int(R['학습 건수'].iloc[0])}건)로 학습한 뒤 같은 70%의 입력값을 다시 넣어 나온 예측을 실제 강도와 비교한 결과. 마지막 열은 같은 회차의 검증용 30% R²(비교용). "
            f"<b>굵게</b> = 학습 R²가 가장 낮은 회차({int(R.loc[R['학습 R²'].idxmin(), '회차'])}회차)와 가장 높은 회차({int(R.loc[R['학습 R²'].idxmax(), '회차'])}회차).", "small")]
AH = ["회차", "학습R²", "MAE", "RMSE", "±5MPa", "±10MPa", "편향", "검증R²"]
cs = ParagraphStyle("ac", fontName="NG", fontSize=6.6, leading=8.2, textColor=INK, alignment=2)
cb = ParagraphStyle("acb", parent=cs, fontName="NGB"); ch = ParagraphStyle("ach", parent=cs, fontName="NGB", alignment=1)
def arow(r):
    st = cb if int(r["회차"]) in ext else cs
    v = [f"{int(r['회차'])}", f"{r['학습 R²']:.3f}", f"{r['학습 MAE']:.2f}", f"{r['학습 RMSE']:.2f}", f"{100 * r['학습 ±5 MPa 이내']:.1f}%",
         f"{100 * r['학습 ±10 MPa 이내']:.1f}%", f"{r['학습 평균 편향']:+.2f}", f"{r['검증 R²']:.3f}"]
    return [Paragraph(x, st) for x in v]
rows_all = [arow(r) for _, r in R.iterrows()]
PER = 50
for start in range(0, len(rows_all), PER * 2):
    left, right = rows_all[start:start + PER], rows_all[start + PER:start + 2 * PER]
    hdr = [Paragraph(h, ch) for h in AH]
    data = [hdr + [Paragraph("", cs)] + hdr]
    for i2 in range(PER):
        data.append((left[i2] if i2 < len(left) else [Paragraph("", cs)] * 8) + [Paragraph("", cs)] + (right[i2] if i2 < len(right) else [Paragraph("", cs)] * 8))
    cw = [0.06, 0.065, 0.055, 0.055, 0.065, 0.07, 0.06, 0.065]
    t = Table(data, colWidths=[w * W for w in cw] + [0.03 * W] + [w * W for w in cw], repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (7, 0), 0.6, colors.HexColor(INK2)), ("LINEBELOW", (9, 0), (16, 0), 0.6, colors.HexColor(INK2)),
                           ("BACKGROUND", (0, 0), (7, 0), colors.HexColor("#e7f0f4")), ("BACKGROUND", (9, 0), (16, 0), colors.HexColor("#e7f0f4")),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2), ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
                          + [("BACKGROUND", (c0, r0), (c0 + 7, r0), colors.HexColor("#f5f6f5")) for r0 in range(2, PER + 1, 2) for c0 in (0, 9)]))
    story += [t] + ([PageBreak()] if start + PER * 2 < len(rows_all) else [])
story += [Spacer(1, 4), P(f"전체 {N:,}회 평균: 학습 R² {R['학습 R²'].mean():.3f}, MAE {R['학습 MAE'].mean():.2f} MPa, RMSE {R['학습 RMSE'].mean():.2f} MPa, "
                          f"±5 MPa {100 * R['학습 ±5 MPa 이내'].mean():.1f}%, ±10 MPa {100 * R['학습 ±10 MPa 이내'].mean():.1f}%, 편향 {R['학습 평균 편향'].mean():+.2f} MPa / 검증 R² {R['검증 R²'].mean():.3f}", "small")]


def footer(c, d):
    c.saveState(); c.setFont("NG", 7.5); c.setFillColor(colors.HexColor(INK2))
    c.drawString(18 * mm, 10 * mm, "콘크리트 강도 ANN 학습 성능 — 무작위 7:3 분할 1,000회, 학습 데이터 70% 기준"); c.drawRightString(A4[0] - 18 * mm, 10 * mm, str(d.page)); c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                  title="콘크리트 강도 ANN 학습 성능 — 1,000회", author="").build(story, onFirstPage=footer, onLaterPages=footer)

# 엑셀
F = Font(name="Arial", size=10); B = Font(name="Arial", size=10, bold=True); HF = PatternFill("solid", fgColor="DDEBF7")
wb = Workbook(); ws = wb.active; ws.title = "1000회 학습 성능"
cols = ["회차", "학습 건수", "학습 R²", "학습 MAE", "학습 RMSE", "학습 ±5 MPa 이내", "학습 ±10 MPa 이내", "학습 상대오차 중앙값", "학습 평균 편향", "검증 R²", "검증 MAE", "학습 R² - 검증 R²"]
fmts = ["0", "0", "0.000", "0.00", "0.00", "0.0%", "0.0%", "0.0%", "+0.00;-0.00", "0.000", "0.00", "+0.000;-0.000"]
for j, c in enumerate(cols, 1):
    x = ws.cell(1, j, c); x.font, x.fill = B, HF; x.alignment = Alignment(wrap_text=True, horizontal="center")
for i, (_, r) in enumerate(R.iterrows(), 2):
    for j, (c, f) in enumerate(zip(cols[:-1], fmts[:-1]), 1):
        x = ws.cell(i, j, int(r[c]) if f == "0" else float(r[c])); x.font = F; x.number_format = f
    x = ws.cell(i, 12, f"=C{i}-J{i}"); x.font = F; x.number_format = fmts[-1]
NN = N + 1; ws.freeze_panes = "B2"; ws.auto_filter.ref = f"A1:L{NN}"
for j, w in enumerate([7, 9, 9, 10, 10, 12, 13, 13, 12, 9, 9, 12], 1): ws.column_dimensions[chr(64 + j)].width = w
s = wb.create_sheet("요약", 0)
s["A1"] = "학습 성능 요약 (학습용 70%를 다시 넣어 실제 강도와 비교, 1,000회) — 값은 '1000회 학습 성능' 시트의 수식"; s["A1"].font = Font(name="Arial", size=12, bold=True)
for j, c in enumerate(["지표", "평균", "중앙값", "표준편차", "2.5%", "97.5%", "최소", "최대"], 1):
    x = s.cell(3, j, c); x.font, x.fill = B, HF
for i, (c, col, f) in enumerate(zip(cols[2:], "CDEFGHIJKL", fmts[2:]), 4):
    rng = f"'1000회 학습 성능'!{col}2:{col}{NN}"; s.cell(i, 1, c).font = F
    for j, fx in enumerate([f"=AVERAGE({rng})", f"=MEDIAN({rng})", f"=STDEV({rng})", f"=PERCENTILE({rng},0.025)", f"=PERCENTILE({rng},0.975)", f"=MIN({rng})", f"=MAX({rng})"], 2):
        x = s.cell(i, j, fx); x.font = F; x.number_format = f
s.column_dimensions["A"].width = 20
for c in "BCDEFGH": s.column_dimensions[c].width = 11
wb.save(XLSX)
print("saved", OUT, XLSX, "| 학습 R²", round(R["학습 R²"].mean(), 4), "검증 R²", round(R["검증 R²"].mean(), 4))
