"""학습된 ANN 가중치로 엑셀 수식만 써서 신경망 계산을 재현하는 파일"""
import json, sys
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter as L
e = json.load(open("/home/user/concrete_strength/model_export.json", encoding="utf-8"))
r = e["reg"]; W1, W2 = r["coefs"]; b1, b2 = r["intercepts"]; sc, mn = r["scale"], r["min"]
assert len(W1) == 8 and len(W1[0]) == 64 and len(W2) == 64 and e["log_age"] and r["activation"] == "tanh"
F = Font(name="Arial", size=10); B = Font(name="Arial", size=10, bold=True); T = Font(name="Arial", size=13, bold=True)
BLUE = Font(name="Arial", size=10, color="0000FF", bold=True); HF = PatternFill("solid", fgColor="DDEBF7"); IN = PatternFill("solid", fgColor="FFF2CC")
wb = Workbook()
# ── 가중치 시트 ──
w = wb.active; w.title = "가중치"
w["A1"] = "학습된 인공신경망의 가중치 (계산기·model_export.json과 같은 값). 입력 8개 → 은닉 뉴런 64개(tanh) → 출력 1개"; w["A1"].font = T
w["A3"] = "① 정규화 기준 (MinMaxScaler): 정규화 값 = 입력 × 배율 + 이동"; w["A3"].font = B
names = ["시멘트", "고로슬래그", "플라이애시", "물", "고성능감수제", "굵은골재", "잔골재", "ln(재령)"]
for j, h in enumerate(["입력", "배율(scale)", "이동(min)"], 1): c = w.cell(4, j, h); c.font, c.fill = B, HF
for i, n in enumerate(names):
    w.cell(5 + i, 1, n).font = F; w.cell(5 + i, 2, sc[i]).font = F; w.cell(5 + i, 3, mn[i]).font = F
w["A15"] = "② 입력층 → 은닉층 가중치 W1 (8행 × 64열) — 행 = 입력, 열 = 뉴런"; w["A15"].font = B
for j in range(64): c = w.cell(16, 2 + j, f"뉴런{j + 1}"); c.font, c.fill = B, HF
for i, n in enumerate(names):
    w.cell(17 + i, 1, n).font = B
    for j in range(64): w.cell(17 + i, 2 + j, W1[i][j]).font = F
w.cell(25, 1, "은닉층 편향 b1").font = B
for j in range(64): w.cell(25, 2 + j, b1[j]).font = F
w["A27"] = "③ 은닉층 → 출력 가중치 W2 (64개)와 출력 편향 b2"; w["A27"].font = B
w.cell(28, 1, "W2").font = B
for j in range(64): w.cell(28, 2 + j, W2[j][0]).font = F
w.cell(29, 1, "b2").font = B; w.cell(29, 2, b2[0]).font = F
w["A31"] = f"가중치·편향 개수: 8×64 + 64 + 64×1 + 1 = {8*64+64+64+1}개 (모두 데이터로 학습한 값)"; w["A31"].font = F
w.column_dimensions["A"].width = 16
# ── 계산 시트 ──
s = wb.create_sheet("신경망 계산", 0)
s["A1"] = "인공신경망 직접 계산 — 노란 칸에 배합을 넣으면 엑셀 수식만으로 신경망이 강도를 계산합니다"; s["A1"].font = T
s["A2"] = "계산기(HTML)와 같은 값이 나오면, 계산기가 이 신경망(가중치 641개)으로 계산한다는 뜻입니다."; s["A2"].font = F
heads = ["입력", "값 (입력)", "신경망 입력값", "정규화 값"]
for j, h in enumerate(heads, 1): c = s.cell(4, j, h); c.font, c.fill = B, HF
ex = [350, 0, 0, 180, 0, 1000, 780, 28]
labels = ["시멘트 (kg/m³)", "고로슬래그 (kg/m³)", "플라이애시 (kg/m³)", "물 (kg/m³)", "고성능감수제 (kg/m³)", "굵은골재 (kg/m³)", "잔골재 (kg/m³)", "재령 (일)"]
for i in range(8):
    rr = 5 + i
    s.cell(rr, 1, labels[i]).font = F
    c = s.cell(rr, 2, ex[i]); c.font = BLUE; c.fill = IN
    s.cell(rr, 3, f"=LN(B{rr})" if i == 7 else f"=B{rr}").font = F
    s.cell(rr, 4, f"=C{rr}*가중치!B{5 + i}+가중치!C{5 + i}").font = F
    s.cell(rr, 4).number_format = "0.0000"
s["E12"] = "← 재령은 로그(ln)를 씌워 넣음"; s["E12"].font = Font(name="Arial", size=9, color="666666")
s["A15"] = "은닉층 64개 뉴런: 뉴런값 = tanh( Σ 정규화 값 × W1 + b1 )"; s["A15"].font = B
for j, h in enumerate(["뉴런", "가중합 (Σ + b1)", "tanh 출력", "× W2"], 1): c = s.cell(16, j, h); c.font, c.fill = B, HF
for k in range(64):
    rr = 17 + k; col = L(2 + k)
    s.cell(rr, 1, k + 1).font = F
    s.cell(rr, 2, f"=SUMPRODUCT($D$5:$D$12,가중치!{col}17:{col}24)+가중치!{col}25").number_format = "0.0000"
    s.cell(rr, 3, f"=TANH(B{rr})").number_format = "0.0000"
    s.cell(rr, 4, f"=C{rr}*가중치!{col}28").number_format = "0.0000"
    for j in (2, 3, 4): s.cell(rr, j).font = F
s["F4"] = "결과"; s["F4"].font = B; s["F4"].fill = HF
s["F5"] = "ANN 예측 강도 (MPa)"; s["F5"].font = B
s["G5"] = "=SUM(D17:D80)+가중치!B29"; s["G5"].font = Font(name="Arial", size=14, bold=True); s["G5"].number_format = "0.00"
s["F6"] = "(계산식: Σ tanh 출력 × W2 + b2)"; s["F6"].font = Font(name="Arial", size=9, color="666666")
c0, c1, c2 = e["sigma_var"]["coef"]
s["F8"] = "확률 계산 (계산기와 같은 식)"; s["F8"].font = B; s["F8"].fill = HF
s["F9"] = "목표 강도 (MPa)"; s["F9"].font = F; c = s["G9"]; c.value = 24; c.font = BLUE; c.fill = IN
s["F10"] = "σ (오차 폭, MPa)"; s["F10"].font = F
s["G10"] = f"=MAX({e['sigma_var']['min']},({c0}+{c1}*G5+({c2})*LN(B12))*SQRT(PI()/2))" if e["chosen"].startswith("σ가변") else f"={e['sigma']}"
s["G10"].number_format = "0.00"; s["G10"].font = F
s["F11"] = "달성 확률"; s["F11"].font = B
s["G11"] = "=1-_xlfn.NORM.S.DIST((G9-G5)/G10,TRUE)"; s["G11"].number_format = "0.0%"; s["G11"].font = Font(name="Arial", size=14, bold=True)
s["F13"] = "예시 배합(보통 콘크리트, 28일, 목표 24)의 계산기 결과: 예측 33.5 ± 5.8 MPa, 확률 94.8%"; s["F13"].font = Font(name="Arial", size=9, color="666666")
for col, wd in zip("ABCDEFG", [20, 12, 14, 13, 4, 24, 14]): s.column_dimensions[col].width = wd
wb.save(sys.argv[1]); print("saved", sys.argv[1])
