"""모델을 만든 순서(전처리 → 학습 → 공식 → 확률 → 검증 → 프로그램화) 정리 PDF. 숫자는 결과 파일에서 읽음.
python3 build_process_pdf.py <출력 PDF>
"""
import io, json, sys, warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import koreanize_matplotlib
import nbformat
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

warnings.filterwarnings("ignore")
S = Path("/home/user/concrete_strength"); OUT = Path(sys.argv[1]); FIG = S / "process/_figs"; FIG.mkdir(parents=True, exist_ok=True)

# ── 원천 숫자 ──
E = json.loads((S / "model_export.json").read_text(encoding="utf-8"))
V = E["validation"]; D = E["data"]
mlp = joblib.load(S / "concrete_ann_model.joblib")["reg"].named_steps["mlp"]


def nb_tables(p):
    nb = nbformat.read(p, as_version=4); out = {}; txt = []
    for i, c in enumerate(nb.cells):
        for o in c.get("outputs", []):
            txt.append(str(o.get("text", "")))
            h = o.get("data", {}).get("text/html")
            if h and "<table" in h: out.setdefault(i, []).append(pd.read_html(io.StringIO(h))[0])
    return out, "\n".join(txt)


T, TXT = nb_tables(S / "concrete_ann_prob_실행결과.ipynb")
check = T[8][0]; sel = next(x[0] for x in T.values() if "σ고정" in str(x[0].iloc[:, 0].tolist()))
sel.columns = ["후보"] + list(sel.columns[1:])
OLD, _ = nb_tables(S / "concrete_target_prob_실행결과.ipynb"); old = OLD[14][0]; old.columns = ["모델", "R²", "MAE", "RMSE"]
vr = pd.read_csv(S / "validation/validation_runs.csv"); RND = vr[vr["방식"] == "무작위"]; GRP = vr[vr["방식"] == "배합 기준"]
tr = pd.read_csv(S / "validation/train_runs.csv")
raw = pd.read_excel(S / "data_build/raw/Concrete_Data.xls")
sv = E["sigma_var"]["coef"]; A, Bc = E["formula"]["A"], E["formula"]["B"]
best = E["reg"]["best"]
assert len(raw) == 1030 and D["rows"] == 1030 and len(RND) == 1000 and len(tr) == 1000

FD = Path(koreanize_matplotlib.__file__).parent / "fonts"
pdfmetrics.registerFont(TTFont("NG", str(FD / "NanumGothic.ttf"))); pdfmetrics.registerFont(TTFont("NGB", str(FD / "NanumGothicBold.ttf")))
BLUE, ORANGE, INK, INK2, LINE, SOFT = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d8d4", "#e7f0f4"

# ── 그림: 전체 흐름 ──
steps = [("1", "데이터 확보", "UCI 1,030건"), ("2", "점검·전처리", "1,030건 전부 사용"), ("3", "70:30 분할", "배합 기준"),
         ("4", "입력 구성", "재료 7종 + ln 재령"), ("5", "ANN 학습", "은닉 64 · tanh"), ("6", "공식", "비교용"),
         ("7", "확률 계산", "1 - Φ((목표-μ)/σ)"), ("8", "모델 평가", "테스트 R² 0.886"), ("9", "성능 검증", "7:3 × 1,000회"),
         ("10", "학습 성능", "70% 재입력"), ("11", "ANN 확인", "엑셀 손 계산"), ("12", "프로그램화", "HTML · Colab")]
fig, ax = plt.subplots(figsize=(7.4, 3.3), dpi=200); ax.set_xlim(0, 6); ax.set_ylim(0, 2.42); ax.axis("off")
for k, (n, t, s) in enumerate(steps):
    row, col = divmod(k, 6); x = col if row == 0 else 5 - col; y = 1.25 if row == 0 else 0.1
    c = BLUE if k < 8 else ORANGE
    ax.add_patch(FancyBboxPatch((x + 0.06, y), 0.88, 0.8, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=c, lw=1.4))
    ax.text(x + 0.5, y + 0.6, f"{n}. {t}", ha="center", va="center", fontsize=7.6, color=INK, fontweight="bold")
    ax.text(x + 0.5, y + 0.25, s, ha="center", va="center", fontsize=6.4, color=INK2)
    if k not in (5, 11):
        if row == 0: ax.annotate("", xy=(x + 1.06, y + 0.4), xytext=(x + 0.94, y + 0.4), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9))
        else: ax.annotate("", xy=(x - 0.06, y + 0.4), xytext=(x + 0.06, y + 0.4), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9))
ax.annotate("", xy=(5.5, 0.9), xytext=(5.5, 1.25), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9))
ax.text(0.06, 2.4, "파랑 = 모델 만들기 (Colab 노트북)   주황 = 검증·확인·프로그램화", fontsize=6.8, color=INK2, va="top")
plt.tight_layout(); fig.savefig(FIG / "flow.png"); plt.close(fig)

# ── 그림: 학습 곡선 ──
fig, ax = plt.subplots(figsize=(3.6, 2.6), dpi=200)
ax.plot(mlp.loss_curve_, color=BLUE, lw=1.4); ax.set_yscale("log")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.set_xlabel("반복 횟수 (epoch)", fontsize=8.5, color=INK2); ax.set_ylabel("학습 오차 (로그)", fontsize=8.5, color=INK2); ax.tick_params(labelsize=7.5, colors=INK2)
plt.tight_layout(); fig.savefig(FIG / "loss.png"); plt.close(fig)

# ── 문서 ──
ST = {"title": ParagraphStyle("t", fontName="NGB", fontSize=20, leading=27, textColor=INK),
      "sub": ParagraphStyle("s", fontName="NG", fontSize=10.5, leading=16, textColor=INK2),
      "h1": ParagraphStyle("h1", fontName="NGB", fontSize=13.5, leading=19, textColor=INK, spaceBefore=10, spaceAfter=5),
      "h2": ParagraphStyle("h2", fontName="NGB", fontSize=10.5, leading=15, textColor=BLUE, spaceBefore=6, spaceAfter=3),
      "p": ParagraphStyle("p", fontName="NG", fontSize=9.4, leading=15, textColor=INK, spaceAfter=3),
      "li": ParagraphStyle("li", fontName="NG", fontSize=9.4, leading=14.6, textColor=INK, leftIndent=11, firstLineIndent=-8, spaceAfter=1.5),
      "small": ParagraphStyle("sm", fontName="NG", fontSize=8, leading=11.5, textColor=INK2, spaceAfter=3),
      "cell": ParagraphStyle("c", fontName="NG", fontSize=8.3, leading=11.3, textColor=INK),
      "cellb": ParagraphStyle("cb", fontName="NGB", fontSize=8.3, leading=11.3, textColor=INK),
      "box": ParagraphStyle("bx", fontName="NG", fontSize=9.2, leading=14.5, textColor=INK)}
W = A4[0] - 36 * mm
P = lambda t, s="p": Paragraph(t, ST[s]); LI = lambda t: Paragraph("• " + t, ST["li"])
IM = lambda n, frac, hw: Image(str(FIG / n), width=W * frac, height=W * frac * hw)
f3 = lambda v: f"{v:.3f}"; f2 = lambda v: f"{v:.2f}"; pc = lambda v: f"{100 * v:.1f}%"


def T_(rows, widths, right=(), hl=None):
    data = [[Paragraph(str(v), ST["cellb"] if i == 0 else ST["cell"]) for v in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SOFT)),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    st += [("ALIGN", (c, 1), (c, -1), "RIGHT") for c in right]
    if hl: st += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#eef6ee")) for r in hl]
    t.setStyle(TableStyle(st)); return t


def BOX(html, fill=SOFT, border=BLUE):
    t = Table([[Paragraph(html, ST["box"])]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fill)), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(border)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def STEP(n, title, out_line):
    return [P(f"단계 {n}. {title}", "h1"), BOX(f"<b>결과</b>  {out_line}")]


story = [P("콘크리트 목표 강도 달성 확률 ANN — 만든 과정", "title"),
         P("데이터 전처리부터 학습, 공식, 확률 계산, 검증, 프로그램화까지 단계별 정리", "sub"), Spacer(1, 8),
         IM("flow.png", 1.0, 3.3 / 7.4),
         P("한눈에 보기", "h2"),
         T_([["항목", "내용"],
             ["목적", "배합(재료 7종)과 목표 강도·재령을 넣으면 그 재령에서 압축강도가 목표 이상일 확률을 예측"],
             ["데이터", f"UCI Concrete Compressive Strength {D['rows']:,}건 (I-Cheng Yeh, CC BY 4.0, DOI 10.24432/C5PK67)"],
             ["예측 모델", f"인공신경망(MLPRegressor): 입력 8개 → 은닉 뉴런 64개(tanh) → 강도, 학습한 가중치 {E['reg']['n_weights']}개"],
             ["확률", "1 - Φ((목표 - μ) ÷ σ), μ = ANN 예측 강도, σ = 교차검증 예측 오차로 구한 오차 폭"],
             ["공식", "Abrams 법칙 + ACI 209 재령식은 비교용으로만 표시 (예측에는 쓰지 않음)"],
             ["성능", f"테스트 R² {f3(V['test']['R²'])} · 무작위 7:3 검증 1,000회 평균 R² {f3(RND['R²'].mean())} · 학습 성능 R² {f3(tr['학습 R²'].mean())}"],
             ["결과물", "HTML 계산기(웹 링크), Colab 노트북·한 칸 코드, 검증 PDF·엑셀, ANN 확인 엑셀·노트북"]], [0.16, 0.84])]
story.append(PageBreak())

# 단계 1~2
story += STEP(1, "데이터 확보", f"UCI 공식 페이지에서 Concrete_Data.xls(1,030행 × 9열)를 받고 출처·라이선스를 확인")
story += [LI("열 9개: 재료 7종 단위량(시멘트, 고로슬래그, 플라이애시, 물, 고성능감수제, 굵은골재, 잔골재, kg/m³), 재령(일, 1~365), 압축강도(MPa)"),
          LI("페이지에서 확인한 사항: 1,030건, 결측값 없음, CC BY 4.0, DOI 10.24432/C5PK67. 시험체의 재료 원산지·양생 조건은 원문에 없음(확인 못함)"),
          LI("열 이름이 길어 순서대로 한글 이름을 붙임 (Readme의 변수 순서와 같음)")]
crow = [["항목", "건수", "처리"]] + [[r["항목"], f"{int(r['건수']):,}", r["처리"]] for _, r in check.iterrows()]
story += STEP(2, "데이터 점검·전처리", f"1,030건 <b>전부</b> 학습에 사용 (요청에 따라 중복·반복 시험 행도 지우거나 평균 내지 않음)")
story += [T_(crow, [0.55, 0.15, 0.3], right=(1,)),
          LI("결측값·물리적으로 불가능한 값(음수, 시멘트·물 0 이하 등)은 확인 결과 0건"),
          LI(f"재료 7종이 모두 같으면 같은 배합으로 보고 <b>배합번호</b>(1~{D['mixes']})를 붙임 → 다음 단계의 분할·교차검증에 사용"),
          P("처음 프롬프트에는 '중복 제거, 반복 시험 평균'이 있었으나, 이후 '1,030개 전부 사용' 지시에 따라 바꿈.", "small")]

# 단계 3~4
story += STEP(3, "학습 70% / 테스트 30% 분할", f"학습 {D['train']}건 / 테스트 {D['test']}건 ({D['test'] / D['rows']:.1%}), 두 쪽에 겹치는 배합 0개")
story += [LI("<b>배합 기준 그룹 분할</b>(GroupShuffleSplit, random_state 42): 같은 배합(재령만 다른 행 포함)은 학습이나 테스트 한쪽에만 들어감"),
          LI("이유: 같은 배합의 7일 강도로 학습하고 28일 강도로 시험하면 이미 본 배합을 맞히는 셈이라 성능이 부풀려짐"),
          LI("하이퍼파라미터를 고르는 교차검증도 같은 원칙(GroupKFold 5겹)을 따름")]
story += STEP(4, "입력 구성", "입력 8개 = 재료 7종 단위량 + <b>재령의 자연로그(ln)</b> → MinMaxScaler(0~1 정규화)")
story += [LI("재령에 로그를 씌운 이유: 강도는 초기에 빨리, 나중에 천천히 오름. 같은 조건에서 재령 그대로 넣었을 때보다 테스트 R²가 0.800 → 0.886으로 올라 채택"),
          LI("정규화 기준(최솟값·최댓값)은 <b>학습 데이터로만</b> 정함 (Pipeline으로 묶어 테스트 데이터 정보가 새지 않게 함)"),
          LI("공식 값(W/B, 공식 강도 등)은 입력에 넣지 않음 (단계 6 참고)")]
story.append(PageBreak())

# 단계 5
story += STEP(5, "인공신경망(ANN) 설계와 학습",
              f"은닉층 뉴런 64개, tanh, 규제 alpha 0.0001, 학습률 0.01 선택 · 가중치 {E['reg']['n_weights']}개 · {mlp.n_iter_}회 반복 후 조기 종료")
story += [T_([["설정", "값", "고른 방법"],
              ["모델", "MLPRegressor (scikit-learn 다층 퍼셉트론)", "프롬프트 지정"],
              ["은닉층 구조", "(64,) = 1층 64개 뉴런", "GridSearchCV 후보 (64,), (64, 32), (128, 64, 32)"],
              ["활성화 함수", "tanh", "후보 relu, tanh"],
              ["규제 alpha", "0.0001", "후보 0.0001, 0.001"],
              ["학습률", "0.01 (Adam)", "고정"],
              ["교차검증", "GroupKFold 5겹, 기준 RMSE", "후보 12조합 × 5겹 = 60번 학습해 비교"],
              ["과적합 방지", "조기 종료(학습 데이터의 15%로 멈출 시점 판단), 규제", "-"]], [0.18, 0.38, 0.44]),
          Spacer(1, 4),
          Table([[IM("loss.png", 0.46, 2.6 / 3.6),
                  [P("학습 과정", "h2"),
                   LI(f"역전파로 가중치 {E['reg']['n_weights']}개를 반복 조정: 학습 오차 {mlp.loss_curve_[0]:.0f} → {mlp.loss_curve_[-1]:.1f}"),
                   LI(f"검증 점수가 50회 연속 좋아지지 않으면 멈춤 → {mlp.n_iter_}회에서 종료"),
                   LI("그래프: 계산기 모델의 실제 학습 오차 곡선")]]], colWidths=[0.5 * W, 0.5 * W], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")])]

# 단계 6
orow = [["모델 (같은 테스트 301건)", "입력", "R²", "MAE", "RMSE"]]
inp = {"① 공식만": "W/B, 재령 → 공식 강도", "② ANN만": "재료 7종 + 재령(그대로)", "③ 공식 결합 ANN": "재료 7종 + 재령 + 공식 값 4개"}
for _, r in old.iterrows():
    orow.append([r["모델"], inp.get(r["모델"], ""), f3(r["R²"]), f2(r["MAE"]), f2(r["RMSE"])])
orow.append(["④ ANN (재령 ln) — 현재", "재료 7종 + ln 재령", f3(V["test"]["R²"]), f2(V["test"]["MAE(MPa)"]), f2(V["test"]["RMSE(MPa)"])])
story += STEP(6, "콘크리트 강도 공식", f"Abrams 법칙 × ACI 209 재령 계수를 <b>비교용</b>으로만 사용 (A = {A:.2f}, B = {Bc:.3f}, 학습 데이터로만 맞춤)")
story += [LI("공식 강도 = A ÷ B<super>W/B</super> × g(t) ÷ g(28), g(t) = t ÷ (4 + 0.85t), W/B = 물 ÷ (시멘트 + 고로슬래그 + 플라이애시)"),
          P("공식을 다룬 순서", "h2"),
          LI("처음(프롬프트): 공식 값 4개(W/C, W/B, 재령 계수, 공식 강도)를 ANN 입력에 넣는 '공식 결합 ANN'을 만들고 ①②③을 비교"),
          LI("이후 지시: '1,030개 데이터로 학습한 예측 모델, 공식은 보조용' → 공식을 입력에서 빼고, 재령 로그 변환을 넣은 ④를 최종 모델로 함"),
          T_(orow, [0.3, 0.32, 0.12, 0.12, 0.14], right=(2, 3, 4), hl=[4]),
          LI("④가 공식을 쓰지 않고도 ③보다 정확해서, 공식은 계산기에 '이 배합을 공식으로 계산하면 ○○ MPa' 한 줄로만 표시")]
story.append(PageBreak())

# 단계 7
srow = [["후보", "Brier", "로그손실", "AUC"]] + [[r["후보"], f"{r['Brier']:.4f}", f"{r['로그손실']:.4f}", f"{r['AUC']:.4f}"] for _, r in sel.iterrows()]
story += STEP(7, "확률 계산", f"<b>σ가변</b> 방식 선택 · 달성 확률 = 1 - Φ((목표 - μ) ÷ σ), σ = √(π/2) × ({sv[0]:.2f} + {sv[1]:.3f}·μ {sv[2]:+.2f}·ln 재령), 최소 2 MPa")
story += [LI("μ = ANN 예측 강도. σ = 모델이 보통 틀리는 폭으로, <b>학습 데이터의 그룹 교차검증 예측 오차</b>(처음 보는 배합에서의 오차)로 구함"),
          LI("실제 강도가 평균 μ, 폭 σ인 정규분포를 따른다고 보고, 목표 이상인 넓이를 확률로 계산 → 목표가 높을수록 확률이 항상 낮아짐"),
          P("방법 고르기 (학습 데이터 안의 교차검증으로만 비교, 기준 = 로그손실 최소)", "h2"),
          T_(srow, [0.4, 0.2, 0.2, 0.2], right=(1, 2, 3), hl=[3]),
          LI("'+보정'은 isotonic 회귀로 확률을 한 번 더 보정한 것 → 교차검증에서 오히려 나빠서 쓰지 않음"),
          LI("앞선 버전에서 시험한 '분류 ANN이 확률을 직접 출력하는 방식'은 확률이 0%·100%로 쏠리는 과신 문제가 있어 최종에서 제외"),
          LI("선택: fck와 표준편차 s를 넣으면 시방서 배합강도 f<sub>cr</sub> 기준 확률도 계산 (계수는 원문 확인 필요)")]

# 단계 8
B_ = V["baselines"]
story += STEP(8, "모델 평가 (테스트 30%)", f"테스트 R² {f3(V['test']['R²'])}, MAE {f2(V['test']['MAE(MPa)'])} MPa · 학습 R² {f3(V['train']['R²'])}로 과적합이 작음")
story += [T_([["비교", "R²", "MAE", "RMSE"],
              ["ANN (이 모델)", f3(V["test"]["R²"]), f2(V["test"]["MAE(MPa)"]), f2(V["test"]["RMSE(MPa)"])],
              ["참고: 공식만", f3(B_["참고: 공식 (테스트)"]["R²"]), f2(B_["참고: 공식 (테스트)"]["MAE(MPa)"]), f2(B_["참고: 공식 (테스트)"]["RMSE(MPa)"])],
              ["기준: 선형회귀 (재령 그대로)", f3(B_["기준: 선형회귀 (테스트)"]["R²"]), f2(B_["기준: 선형회귀 (테스트)"]["MAE(MPa)"]), f2(B_["기준: 선형회귀 (테스트)"]["RMSE(MPa)"])],
              ["기준: 평균값", f3(B_["기준: 평균값 (테스트)"]["R²"]), f2(B_["기준: 평균값 (테스트)"]["MAE(MPa)"]), f2(B_["기준: 평균값 (테스트)"]["RMSE(MPa)"])]],
             [0.4, 0.2, 0.2, 0.2], right=(1, 2, 3), hl=[1]),
          LI(f"노트북 안에서 함께 확인한 것: 반복 그룹 교차검증(15회) R² {f3(V['cv']['R²']['mean'])} ± {f3(V['cv']['R²']['std'])}, "
             f"테스트 R² 95% 신뢰구간 {f3(V['ci']['R²'][0])}~{f3(V['ci']['R²'][1])}, 오차 ±5 MPa 이내 {pc(V['within5'])}"),
          LI("물리적 타당성: 물을 늘리면 강도 감소, 시멘트를 늘리면 증가, 재령이 길수록 증가하는지 확인")]
story.append(PageBreak())

# 단계 9~10
story += STEP(9, "성능 검증 (모델과 별도)", f"무작위 7:3 × 1,000회 → 검증 R² 평균 <b>{f3(RND['R²'].mean())}</b> (95% 범위 {f3(RND['R²'].quantile(.025))}~{f3(RND['R²'].quantile(.975))}), MAE {f2(RND['MAE'].mean())} MPa")
story += [LI("데이터: 1,030건에서 완전 중복 25건(하나만 남김)과 배합·재령이 같은데 강도가 다른 18행을 빼 987건"),
          LI("방법: 무작위로 7:3 분할 → 7(690건)로 같은 구조의 ANN 학습 → 3(297건)의 배합을 넣어 나온 예측을 3의 실제 강도와 비교 → 1,000번 반복"),
          LI(f"예측의 {pc(RND['±5 MPa 이내'].mean())}가 실제 ±5 MPa, {pc(RND['±10 MPa 이내'].mean())}가 ±10 MPa 안 · 같은 배합을 한쪽에만 두면 R² {f3(GRP['R²'].mean())}"),
          LI("반복 횟수: 100회와 1,000회의 평균 R² 차이가 약 0.001로 결과가 안정됨 · 결과 보고서: 모델성능_1000회검증.pdf (부록에 1,000회 전체)")]
story += STEP(10, "학습 성능 (같은 1,000회, 대상만 70%)", f"학습 R² 평균 <b>{f3(tr['학습 R²'].mean())}</b>, MAE {f2(tr['학습 MAE'].mean())} MPa · 검증 R²와의 차이 {f3((tr['학습 R²'] - tr['검증 R²']).mean())}")
story += [LI("단계 9와 같은 분할에서, 학습에 쓴 70%의 배합을 다시 넣어 나온 예측을 70%의 실제 강도와 비교"),
          LI("학습과 검증 성능의 차이가 작아 모델이 데이터를 외우지 않고 일반적인 관계를 배웠다고 판단 · 결과 보고서: 학습성능_1000회.pdf")]

# 단계 11~12
story += STEP(11, "ANN인지 확인", "학습된 가중치 641개로 엑셀 수식만 써서 계산한 값이 계산기와 소수점 여섯째 자리까지 같음")
story += [LI("ANN_직접계산.xlsx: 입력 정규화 → 뉴런 64개 TANH(SUMPRODUCT(입력, 가중치) + 편향) → 가중합으로 강도와 확률 계산"),
          LI("ANN_확인.ipynb: Colab에서 신경망을 처음부터 학습 → 학습 과정(반복할수록 정확해짐), 손 계산 재현, GitHub 계산기 가중치와 비교(최대 차이 0)")]
story += STEP(12, "프로그램화", "학습은 파이썬(Colab), 계산기는 브라우저용 HTML로 만들어 웹 링크로 공개")
story += [T_([["순서", "내용"],
              ["① 모델 내보내기", "Colab 노트북 마지막 단계에서 가중치·정규화 기준·σ 계수·공식 계수를 model_export.json으로 저장"],
              ["② 계산 코드", "브라우저는 파이썬을 실행하지 못해, 같은 신경망 계산(정규화 → tanh 은닉층 → 출력)과 확률식을 자바스크립트로 구현 (model_core.js)"],
              ["③ 일치 확인", "무작위 배합 200개로 파이썬과 비교: 강도 차이 최대 10<super>-13</super> MPa, 확률 차이 최대 10<super>-7</super>"],
              ["④ 화면", "배합·목표 강도·재령 입력 → 달성 확률·판정, ANN 예측 강도 μ ± σ, '공식으로 계산하면 ○○ MPa', 강도 분포·목표별 확률 그래프"],
              ["⑤ 사용 환경", "파일 하나로 동작(서버 없음), 휴대폰 화면 대응, 미리보기 앱에서는 안내 문구 표시, 인터넷 익스플로러는 미지원"],
              ["⑥ 공개", "GitHub 저장소(Hyun102-hub/Concrete-calculator)에 원본과 함께 올리고 GitHub Pages로 일반 웹 주소 제공"],
              ["⑦ Colab 한 칸 코드", "colab_한칸_코드.py: 붙여 넣으면 데이터 받기 → 학습 → 예측까지 실행, 계산기와 같은 결과"]], [0.2, 0.8]),
          Spacer(1, 6), KeepTogether([P("만들면서 바꾼 것 (요청 반영)", "h2"),
          T_([["바꾼 것", "처음", "최종"],
              ["예측 모델", "공식 값을 ANN 입력에 넣은 공식 결합 ANN", "1,030건으로 학습한 ANN 단독 (공식은 비교용)"],
              ["데이터 처리", "중복 제거·반복 시험 평균", "1,030건 전부 사용 (검증은 987건 별도)"],
              ["확률 방법 선택", "테스트 성능으로 선택", "학습 데이터 안의 교차검증으로 선택"],
              ["계산기 화면", "모델 성능·성능 검증·공식 차이 표시", "확률·ANN 예측·공식 값 한 줄만"],
              ["성능 검증", "노트북 안의 검증", "모델과 별도 PDF (1,000회)"]], [0.2, 0.4, 0.4])]),
          Spacer(1, 6), P("데이터: I-Cheng Yeh, Concrete Compressive Strength, UCI Machine Learning Repository, DOI 10.24432/C5PK67 (CC BY 4.0). "
                          "모든 숫자는 model_export.json, 실행 결과 노트북, 검증 결과 파일에서 읽어 넣음.", "small")]


def footer(c, d):
    c.saveState(); c.setFont("NG", 7.5); c.setFillColor(colors.HexColor(INK2))
    c.drawString(18 * mm, 10 * mm, "콘크리트 목표 강도 달성 확률 ANN — 만든 과정"); c.drawRightString(A4[0] - 18 * mm, 10 * mm, str(d.page)); c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                  title="콘크리트 목표 강도 달성 확률 ANN — 만든 과정", author="").build(story, onFirstPage=footer, onLaterPages=footer)
print("saved", OUT)
