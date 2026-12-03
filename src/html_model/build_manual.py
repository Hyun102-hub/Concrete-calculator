"""HTML 계산기 사용 설명서 PDF (현재 모델: ANN 단독, 공식은 비교용). 예시 숫자는 계산기 코드(model_core.js)로 직접 계산.
python3 build_manual_v2.py <출력 PDF 경로>
"""
import json, subprocess, sys
from pathlib import Path

import koreanize_matplotlib
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

S = Path("/home/user/concrete_strength"); SHOT = S / "manual/shots_v2"; OUT = Path(sys.argv[1])
CORE, MODEL = S / "html_model/model_core.js", S / "model_export.json"
FD = Path(koreanize_matplotlib.__file__).parent / "fonts"
pdfmetrics.registerFont(TTFont("NG", str(FD / "NanumGothic.ttf"))); pdfmetrics.registerFont(TTFont("NGB", str(FD / "NanumGothicBold.ttf")))

JS = r"""
const M=require(process.argv[1]);const e=require(process.argv[2]);
const P={보통:{"시멘트":350,"고로슬래그":0,"플라이애시":0,"물":180,"고성능감수제":0,"굵은골재":1000,"잔골재":780},
 혼화재:{"시멘트":250,"고로슬래그":100,"플라이애시":50,"물":170,"고성능감수제":8,"굵은골재":950,"잔골재":780},
 슬래그:{"시멘트":200,"고로슬래그":180,"플라이애시":0,"물":175,"고성능감수제":6,"굵은골재":960,"잔골재":780}};
const r={};const pr=(m,a,t)=>+(100*M.probability(e,m,a,t)).toFixed(1);
for(const [k,m] of Object.entries(P)){const s=M.strength(e,m,28);r[k]={mu:+s.mu.toFixed(1),sd:+s.sigma.toFixed(1),f:+s.formula.toFixed(1),
 wb:+s.wb.toFixed(3),wc:+s.wc.toFixed(3),sum:Object.values(m).reduce((a,b)=>a+b,0)};}
r.p={보통24:pr(P.보통,28,24),보통35:pr(P.보통,28,35),혼화재40:pr(P.혼화재,28,40),슬래그30:pr(P.슬래그,28,30)};
r.age={보통:[7,28,91].map(a=>[a,+M.strength(e,P.보통,a).mu.toFixed(1),pr(P.보통,a,24)]),혼화재:[7,28,91].map(a=>pr(P.혼화재,a,40))};
r.water=[190,180,170,160].map(w=>{const m={...P.보통,"물":w};return [w,+M.strength(e,m,28).mu.toFixed(1),pr(m,28,30)]});
r.fcr=[[24,null],[24,3],[40,4]].map(([f,s])=>[f,s,+M.requiredStrength(f,s).toFixed(1)]);
r.fck24=[pr(P.보통,28,24),pr(P.보통,28,M.requiredStrength(24,3))];
console.log(JSON.stringify(r));"""
N = json.loads(subprocess.run(["node", "-e", JS, str(CORE), str(MODEL)], capture_output=True, text=True, check=True).stdout)
E = json.loads(MODEL.read_text(encoding="utf-8")); R = E["ranges"]
vr = pd.read_csv(S / "validation/validation_runs.csv"); RND = vr[vr["방식"] == "무작위"]; GRP = vr[vr["방식"] == "배합 기준"]
tr = pd.read_csv(S / "validation/train_runs.csv")
b, h = N["보통"], N["혼화재"]
assert N["p"]["보통24"] == 94.8 and b["mu"] == 33.5 and b["f"] == 34.1   # 검수에서 확인한 값

INK, INK2, BLUE, LINE, FILL, SOFT = "#1c2226", "#4f5a60", "#1d6a86", "#d3d8d8", "#e7f0f4", "#f5f6f5"
ST = {"title": ParagraphStyle("t", fontName="NGB", fontSize=22, leading=30, textColor=INK),
      "sub": ParagraphStyle("s", fontName="NG", fontSize=11, leading=17, textColor=INK2),
      "h1": ParagraphStyle("h1", fontName="NGB", fontSize=15, leading=21, textColor=INK, spaceBefore=4, spaceAfter=8),
      "h2": ParagraphStyle("h2", fontName="NGB", fontSize=11.5, leading=17, textColor=BLUE, spaceBefore=10, spaceAfter=4),
      "p": ParagraphStyle("p", fontName="NG", fontSize=9.6, leading=15.5, textColor=INK, spaceAfter=4),
      "li": ParagraphStyle("li", fontName="NG", fontSize=9.6, leading=15, textColor=INK, leftIndent=11, firstLineIndent=-8, spaceAfter=2),
      "small": ParagraphStyle("sm", fontName="NG", fontSize=8.2, leading=12, textColor=INK2, spaceAfter=3),
      "cap": ParagraphStyle("cap", fontName="NG", fontSize=8, leading=11, textColor=INK2, alignment=TA_CENTER, spaceAfter=6),
      "cell": ParagraphStyle("c", fontName="NG", fontSize=8.6, leading=12, textColor=INK),
      "cellb": ParagraphStyle("cb", fontName="NGB", fontSize=8.6, leading=12, textColor=INK),
      "box": ParagraphStyle("bx", fontName="NG", fontSize=9.4, leading=15, textColor=INK)}
W = A4[0] - 36 * mm
P = lambda t, s="p": Paragraph(t, ST[s]); LI = lambda t: Paragraph("• " + t, ST["li"])


def T(rows, widths, right=(), bold_row=None):
    data = [[Paragraph(str(v), ST["cellb"] if i == 0 or i == bold_row else ST["cell"]) for v in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(FILL)),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    st += [("ALIGN", (c, 1), (c, -1), "RIGHT") for c in right]
    if bold_row: st.append(("BACKGROUND", (0, bold_row), (-1, bold_row), colors.HexColor("#eef6ee")))
    t.setStyle(TableStyle(st)); return t


def IMG(name, frac=1.0, cap=None, max_h=None, inline=False):
    w, hh = PILImage.open(SHOT / name).size; dw = W * frac; dh = dw * hh / w
    if max_h and dh > max_h: dh = max_h; dw = dh * w / hh
    out = [Image(str(SHOT / name), width=dw, height=dh)] + ([P(cap, "cap")] if cap else [])
    return out if inline else KeepTogether(out)


def BOX(html, fill=SOFT, border=LINE):
    t = Table([[Paragraph(html, ST["box"])]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fill)), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(border)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


fr = N["fcr"]
story = [Spacer(1, 24), P("콘크리트 목표 강도 달성 확률 계산기", "title"), Spacer(1, 4),
         P("사용 설명서 · 화면의 각 칸이 무엇을 뜻하는지, 어떻게 쓰고 해석하는지", "sub"), Spacer(1, 12),
         BOX("<b>사이트</b>  https://hyun102-hub.github.io/Concrete-calculator/<br/>"
             "<b>저장소</b>  https://github.com/Hyun102-hub/Concrete-calculator<br/>"
             f"<b>한 줄 요약</b>  콘크리트 배합(재료 7종)과 목표 강도·재령을 넣으면, 실험 데이터 1,030건으로 학습한 인공신경망(ANN)이 그 재령에서 압축강도가 목표 이상일 확률을 계산합니다. "
             "같은 배합을 공식(Abrams·ACI 209)으로 계산한 강도도 참고로 보여 줍니다. 계산은 브라우저 안에서만 이루어집니다.", fill=FILL, border=BLUE),
         Spacer(1, 10), IMG("full.png", 0.72, "전체 화면 (PC, 예시: 보통 콘크리트 · 목표 24 MPa · fck 24, s 3 입력)", max_h=112 * mm), Spacer(1, 2), P("차례", "h2")]
for t_ in ["1. 화면 구성", "2. 배합 입력 칸", "3. 결과 칸", "4. 그래프 읽는 법", "5. 설계기준강도(fck) 보기", "6. 데이터와 계산 방식",
           "7. 활용 예시", "8. 주의할 점", "9. 여는 방법 (PC · 휴대폰)", "10. 이해 점검 문제"]:
    story.append(P(t_, "small"))
story.append(PageBreak())

story += [P("1. 화면 구성", "h1"),
          T([["영역", "위치", "하는 일"], ["① 배합 입력", "왼쪽", "예시 버튼, 재료 7종, 목표 강도·재령, fck 보기, W/B·W/C·합계"],
             ["② 결과", "오른쪽", "달성 확률·판정, ANN 예측 강도, 공식 계산 강도, 그래프 2개, fck 결과, 경고"],
             ["③ 데이터와 계산 방식", "아래", "어떤 데이터와 방법으로 계산하는지 요약"]], [0.24, 0.16, 0.6]),
          Spacer(1, 6),
          LI("<b>계산 버튼이 없습니다.</b> 입력칸을 하나만 바꿔도 결과가 바로 다시 계산됩니다."),
          LI("휴대폰에서는 ①→②→③ 순서로 세로로 놓이고, 화면 맨 아래에 <b>확률과 판정이 항상 보이는 막대</b>가 생깁니다. 막대를 누르면 결과 칸으로 이동합니다."),
          LI("모델 성능과 검증 결과는 계산기에 넣지 않고 별도 보고서(모델성능_1000회검증.pdf, 학습성능_1000회.pdf)로 정리했습니다."),
          Spacer(1, 6), IMG("phone.png", 0.34, "휴대폰 화면 (아래 고정 막대에 확률·판정 표시)", max_h=115 * mm)]
story.append(PageBreak())

story += [P("2. 배합 입력 칸", "h1"),
          Table([[IMG("form.png", 0.44, "배합 입력 칸 (fck 보기를 펼친 상태)", max_h=120 * mm, inline=True),
                  [P("예시 배합 불러오기", "h2"),
                   P("누르면 재료·목표 강도·재령(28일)이 한꺼번에 채워집니다. 실제 배합표가 아니라 써 보기 위한 예시입니다."),
                   T([["버튼", "특징", "목표", "결과"], ["보통 콘크리트", "시멘트만", "24", f"{N['p']['보통24']}%"],
                      ["혼화재 + 감수제", "슬래그·플라이애시·감수제", "40", f"{N['p']['혼화재40']}%"],
                      ["슬래그 다량", "시멘트 일부를 슬래그로", "30", f"{N['p']['슬래그30']}%"]], [0.15, 0.2, 0.07, 0.09], right=(2, 3)),
                   P("목표 강도 · 재령", "h2"),
                   LI("<b>목표 강도(MPa)</b>: 이 강도 이상 나오길 원하는 기준값. 범위 제한 없음"),
                   LI("<b>재령(일)</b>: 타설 후 며칠째 강도를 볼지. 기본 28일, 학습 범위 1~365일")]]],
                colWidths=[0.47 * W, 0.53 * W], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
          P("재료 7종 (단위: kg, 콘크리트 1 m³당)", "h2"),
          T([["칸", "뜻", "학습 범위 (이름 옆 회색 숫자)"]] +
            [[k, d_, f"{R[k][0]:g}–{R[k][1]:g}"] for k, d_ in [("시멘트", "굳으면서 강도를 내는 주재료"), ("고로슬래그", "제철 부산물 미분말. 시멘트 일부 대체, 장기 강도가 잘 오름"),
                                                              ("플라이애시", "화력발전 부산물. 시멘트 대체재"), ("물", "단위수량. 많을수록 강도가 낮아짐"),
                                                              ("고성능감수제", "물을 덜 넣고도 잘 흐르게 하는 혼화제"), ("굵은골재", "자갈"), ("잔골재", "모래")]],
            [0.16, 0.56, 0.28], right=(2,)),
          Spacer(1, 4),
          LI("회색 숫자는 <b>모델이 학습한 값의 최솟값~최댓값</b>입니다. 벗어나면 입력칸이 노랗게 바뀌고 경고가 뜹니다."),
          LI("쓰지 않는 재료는 <b>0</b>을 넣습니다. 시멘트와 물은 0보다 커야 합니다."),
          KeepTogether([P("아래 회색 상자 3개", "h2"),
                        T([["상자", "계산", "의미"],
                           ["W/B 물-결합재비", "물 ÷ (시멘트 + 슬래그 + 플라이애시)", f"강도를 가장 잘 설명하는 값. 작을수록 강함. 학습 범위 {R['W/B'][0]:.3f}~{R['W/B'][1]:.3f}"],
                           ["W/C 물-시멘트비", "물 ÷ 시멘트", "혼화재를 뺀 값. 혼화재 배합에서는 W/B보다 크게 나옴"],
                           ["단위량 합계", "재료 7종의 합", "1 m³의 무게. 보통 2,200~2,550 kg. 크게 벗어나면 입력 실수 의심"]], [0.2, 0.33, 0.47]),
                        P(f"예: 혼화재 배합은 W/C {h['wc']:.3f}, W/B {h['wb']:.3f}. 혼화재도 결합재 역할을 하므로 W/C만 보면 실제보다 약해 보입니다.", "small")])]

story += [Spacer(1, 10), P("3. 결과 칸", "h1"), IMG("head.png", 0.62, "달성 확률과 판정"),
          P("큰 숫자: 달성 확률", "h2"),
          P(f"\"재령 ○일에 ○ MPa 이상일 확률\"입니다. {N['p']['보통24']}%는 <b>비슷한 배합을 100번 만들면 약 95번은 목표를 넘는다고 모델이 예측</b>한다는 뜻입니다."),
          P("판정 (색깔 표시)", "h2"),
          T([["확률", "판정", "색"], ["80% 이상", "시험해 볼 가치가 높음", "초록"], ["50~80%", "가능성 있음 · 배합 조정 검토", "주황"],
             ["20~50%", "가능성 낮음 · 배합 수정 권장", "빨강"], ["20% 미만", "달성 어려움", "빨강"]], [0.2, 0.55, 0.25]),
          P("판정 구간은 참고용으로 정한 값이며 시방서 기준이 아닙니다. 과제에 맞게 바꿀 수 있습니다.", "small"),
          P("숫자 2개", "h2"), IMG("stats.png", 0.9),
          T([["칸", "뜻", "예 (보통 콘크리트, 28일)"],
             ["ANN 예측 강도 μ ± σ", "인공신경망이 예측한 강도(μ)와 모델이 보통 틀리는 폭(σ)", f"{b['mu']} ± {b['sd']} MPa"],
             ["이 배합을 공식(Abrams·ACI 209)으로 계산하면", "같은 배합을 물-결합재비 공식과 재령식으로 계산한 강도 (참고용, 예측에는 쓰지 않음)", f"{b['f']} MPa"]], [0.3, 0.45, 0.25]),
          Spacer(1, 4),
          LI(f"σ = {b['sd']}는 \"실제 강도가 대략 {b['mu']} ± {b['sd']} MPa 사이일 가능성이 높다\"는 정도로 이해하면 됩니다."),
          LI("ANN 예측과 공식 값이 비슷하면 두 방법이 같은 결론이고, 크게 다르면 혼화재·감수제처럼 공식이 반영하지 못하는 효과가 큰 배합일 가능성이 높습니다."),
          LI("<b>맨 아래 회색 문구</b>: 이 확률에는 현장에서 날마다 생기는 품질 변동이 들어 있지 않으므로 <b>강도 시험을 대신할 수 없습니다</b>.")]
story.append(PageBreak())

story += [P("4. 그래프 읽는 법", "h1"), P("그래프 1 · 예상 강도 분포와 목표 강도", "h2"), IMG("dist.png", 0.8),
          LI("종 모양 가운데 점선이 ANN 예측 강도 μ, 종의 폭이 σ입니다."),
          LI("진한 세로선이 목표 강도입니다. <b>목표선 오른쪽 색칠한 넓이가 달성 확률</b>입니다."),
          LI("목표가 종의 왼쪽 끝에 있으면 거의 다 색칠되어 확률이 높고, 가운데에 있으면 절반이라 약 50%입니다."),
          P("그래프 2 · 목표 강도를 바꾸면", "h2"), IMG("curve.png", 0.8),
          LI("가로축은 목표 강도(5~85 MPa), 세로축은 달성 확률입니다. 점이 지금 입력한 목표입니다."),
          LI("곡선이 100%에서 0%로 떨어지는 구간이 이 배합의 '한계 강도대'입니다."),
          LI("\"이 배합으로 80% 확률을 지키는 최대 목표는?\"을 곡선에서 바로 읽을 수 있습니다.")]

story += [Spacer(1, 6), P("5. 설계기준강도(fck) 보기", "h1"),
          P("배합 입력 칸의 <b>설계기준강도(fck)로도 보기</b>를 눌러 펼치면 입력할 수 있습니다 (선택 사항)."),
          LI("<b>fck</b>: 구조 설계에서 정한 강도. \"24 MPa 콘크리트\"의 24"),
          LI("<b>표준편차 s</b>: 공장·현장에서 같은 배합이 얼마나 들쭉날쭉한지. 모르면 비워 둠"),
          LI("입력하면 시방서식으로 <b>배합강도 f<sub>cr</sub></b>(편차를 감안해 fck보다 높게 잡는 목표)을 계산합니다."),
          Spacer(1, 4),
          T([["입력", "계산된 fcr", "사용한 식"],
             [f"fck {fr[0][0]}, s 없음", f"{fr[0][2]} MPa", "s가 없을 때: 21 ≤ fck ≤ 35 → fck + 8.5"],
             [f"fck {fr[1][0]}, s = {fr[1][1]}", f"{fr[1][2]} MPa", "fck ≤ 35: max(fck + 1.34s, (fck - 3.5) + 2.33s)"],
             [f"fck {fr[2][0]}, s = {fr[2][1]}", f"{fr[2][2]} MPa", "fck > 35: max(fck + 1.34s, 0.9fck + 2.33s)"]], [0.22, 0.18, 0.6], right=(1,)),
          Spacer(1, 6), IMG("fck.png", 0.7, "보통 콘크리트에 fck 24, s 3을 넣었을 때"),
          LI(f"<b>fck 기준</b>({fr[1][0]} MPa 이상): {N['fck24'][0]}% — 설계강도를 넘을 확률"),
          LI(f"<b>fcr 기준</b>({fr[1][2]} MPa 이상): {N['fck24'][1]}% — 편차 여유까지 감안한 목표를 넘을 확률이라 더 엄격함"),
          Spacer(1, 4), BOX("f<sub>cr</sub> 계수는 콘크리트 표준시방서의 배합강도 식으로 알려진 형태입니다. <b>보고서에 쓰기 전에 시방서 원문으로 확인하세요.</b>",
                            fill="#fbedd5", border="#a86400")]
story.append(Spacer(1, 10))

story += [P("6. 데이터와 계산 방식", "h1"), IMG("about.png", 0.9, "계산기 아래쪽의 '데이터와 계산 방식' 칸"),
          LI(f"UCI Concrete Compressive Strength <b>1,030건 전부</b> 사용 (서로 다른 배합 {E['data']['mixes']}개, 재령 1~365일)"),
          LI("같은 배합은 학습·테스트 한쪽에만 들어가도록 배합 기준으로 나눔 → 성적이 부풀려지지 않음"),
          LI(f"예측 모델: 인공신경망(은닉층 뉴런 64개, tanh, 가중치 {E['reg']['n_weights']}개), 입력 8개 = 재료 7종 + 재령(로그 변환)"),
          LI("확률 = 1 - Φ((목표 - μ) ÷ σ). μ는 ANN 예측 강도, σ는 교차검증 예측 오차로 구한 오차 폭"),
          LI(f"비교용 공식: Abrams 법칙 f = A ÷ B<super>W/B</super> (A = {E['formula']['A']:.2f}, B = {E['formula']['B']:.3f}) × ACI 209 재령 계수 t ÷ (4 + 0.85t). <b>예측에는 쓰지 않음</b>"),
          P("성능 (계산기에는 표시하지 않음, 별도 보고서)", "h2"),
          T([["검증", "결과", "보고서"],
             ["무작위 7:3 분할 1,000회 (중복·충돌 제외 987건)", f"검증 R² 평균 {RND['R²'].mean():.3f}, MAE {RND['MAE'].mean():.2f} MPa, ±5 MPa 이내 {100 * RND['±5 MPa 이내'].mean():.1f}%", "모델성능_1000회검증.pdf"],
             ["같은 분할에서 학습 데이터 70% 재입력", f"학습 R² 평균 {tr['학습 R²'].mean():.3f}, MAE {tr['학습 MAE'].mean():.2f} MPa", "학습성능_1000회.pdf"],
             ["처음 보는 배합만 검증 (배합 기준 7:3, 1,000회)", f"R² 평균 {GRP['R²'].mean():.3f}", "모델성능_1000회검증.pdf"]], [0.36, 0.42, 0.22])]

ag = N["age"]
story += [P("7. 활용 예시", "h1"),
          P("① 이 배합으로 시험해 볼까?", "h2"),
          P("배합과 목표를 넣고 확률이 <b>80% 이상</b>이면 시험할 가치가 있고, 낮으면 배합부터 고칩니다. 확률은 1차 선별용이며, 최종 판단은 실제 강도 시험으로 합니다."),
          KeepTogether([P("② 어떤 재료를 바꾸면 좋아질까? (보통 콘크리트, 목표 30 MPa)", "h2"),
                        T([["물 (kg)", "ANN 예측 강도 (MPa)", "30 MPa 달성 확률"]] + [[w, f"{m:.1f}", f"{q}%"] for w, m, q in N["water"]], [0.3, 0.35, 0.35], right=(0, 1, 2)),
                        P("재료를 하나씩 바꿔 보는 <b>\"만약에\" 실험</b>이 가장 쓸모 있는 사용법입니다.", "small")]),
          KeepTogether([P("③ 언제쯤 강도가 날까? (재령만 바꾸기)", "h2"),
                        T([["재령", "보통 콘크리트 예측 강도", "보통 · 목표 24 MPa", "혼화재 + 감수제 · 목표 40 MPa"]] +
                          [[f"{a}일", f"{m} MPa", f"{q}%", f"{ag['혼화재'][i]}%"] for i, (a, m, q) in enumerate(ag["보통"])], [0.16, 0.3, 0.24, 0.3], right=(1, 2, 3)),
                        P("슬래그·플라이애시를 쓴 배합은 초기 강도가 늦게 오르는 특성이 그대로 보입니다.", "small")])]
story.append(Spacer(1, 10))

story += [P("8. 주의할 점", "h1"),
          T([["상황", "올바른 이해"],
             ["확률 99%가 나옴", "\"반드시 된다\"가 아님. 정규분포 가정 때문에 극단적인 확률은 과장될 수 있음"],
             ["노란 경고가 뜸", "숫자가 나와도 쓰면 안 되는 결과 (학습 범위 밖)"],
             ["단위량 합계가 1,500이나 3,000", "입력 실수일 가능성이 큼 (보통 2,200~2,550)"],
             ["W/C만 보고 판단", "혼화재 배합은 W/B를 볼 것"],
             ["재령을 안 바꿈", "기본 28일. 7일 강도는 재령을 7로"],
             ["60 MPa 이상 고강도 배합", "고강도는 데이터가 적어 실제보다 낮게 예측하는 경향이 있음"],
             ["국내 레미콘 배합에 그대로 적용", "해외 실험 자료로 학습해 재료 특성이 다를 수 있음"],
             ["결과를 시험 대신 제출", "안 됨. 1차 선별용"]], [0.32, 0.68]),
          Spacer(1, 6), IMG("warn.png", 0.8, "학습 범위를 벗어났을 때의 경고 (시멘트 600 kg 입력)"),
          Spacer(1, 4), P("9. 여는 방법", "h1"),
          T([["환경", "방법"], ["PC", "사이트 주소를 Chrome·Edge·Safari로 열거나, HTML 파일을 브라우저로 열기"],
             ["휴대폰 · 아이패드", "사이트 주소를 Safari·Chrome으로 열기 (로그인 필요 없음)"],
             ["카카오톡 · 파일 앱 미리보기", "계산이 실행되지 않음 → 노란 안내가 뜨면 주소를 웹 브라우저로 열기"],
             ["인터넷 익스플로러", "지원 안 함 (2022년 지원 종료). Edge를 쓸 것"],
             ["Colab (파이썬)", "colab_한칸_코드.py를 한 칸에 붙여 넣고 실행하면 같은 결과"]], [0.3, 0.7]),
          Spacer(1, 6), IMG("nojs.png", 0.85, "미리보기 앱으로 열었을 때 나오는 안내"),
          LI("입력한 값은 어디로도 전송되지 않습니다. 모든 계산이 브라우저 안에서만 이루어집니다.")]
story.append(PageBreak())
story += [P("10. 이해 점검 문제", "h1"),
          P("1. 확률이 50% 근처일 때, 그래프 1에서 목표선은 어디에 있을까?"),
          P(f"2. W/C {h['wc']:.2f}, W/B {h['wb']:.2f}인 배합은 왜 W/C에 비해 강할까?"),
          P("3. fck 기준 확률보다 fcr 기준 확률이 항상 낮거나 같은 이유는?"),
          P("4. 시멘트에 600을 넣으면 어떤 일이 생기고, 결과를 믿어도 될까?"),
          P("5. ANN 예측 강도와 공식 계산 강도 중 확률 계산에 쓰이는 것은?"),
          Spacer(1, 4),
          BOX("<b>답</b><br/>1. 종 모양 가운데(μ) 근처. 색칠한 넓이가 절반이다.<br/>"
              "2. 슬래그·플라이애시도 결합재로 강도를 내기 때문. W/B가 실제 강도를 더 잘 반영한다.<br/>"
              "3. fcr이 fck보다 높은 목표이고, 목표가 높을수록 확률은 낮아지기 때문.<br/>"
              f"4. 학습 범위({R['시멘트'][0]:g}~{R['시멘트'][1]:g})를 벗어나 입력칸이 노랗게 바뀌고 경고가 뜬다. 결과는 믿기 어렵다.<br/>"
              "5. ANN 예측 강도. 공식 값은 비교용으로만 표시한다."),
          Spacer(1, 8), P("데이터: I-Cheng Yeh, Concrete Compressive Strength, UCI Machine Learning Repository, DOI 10.24432/C5PK67 (CC BY 4.0). "
                          "이 설명서의 예시 숫자는 계산기와 같은 계산 코드로 직접 계산해 넣었습니다.", "small")]


def footer(c, d):
    c.saveState(); c.setFont("NG", 7.5); c.setFillColor(colors.HexColor(INK2))
    c.drawString(18 * mm, 10 * mm, "콘크리트 목표 강도 달성 확률 계산기 — 사용 설명서"); c.drawRightString(A4[0] - 18 * mm, 10 * mm, str(d.page)); c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                  title="콘크리트 목표 강도 달성 확률 계산기 — 사용 설명서", author="").build(story, onFirstPage=footer, onLaterPages=footer)
print("saved", OUT, json.dumps({k: N[k] for k in ("p", "water", "fck24")}, ensure_ascii=False))
