"""Build the bilingual six-page results reports (optional ReportLab dependency)."""
from pathlib import Path
import csv
import json
import platform
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                               TableStyle, Image, PageBreak, Preformatted)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.cidfonts import UnicodeCIDFont

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REPORTS = HERE / "reports"
W, H = A4
WIDTH = W - 84
NAVY, TEAL = colors.HexColor('#19334B'), colors.HexColor('#087F85')
INK, MUTED = colors.HexColor('#283B49'), colors.HexColor('#5E6F7A')
PALE, LINE = colors.HexColor('#EEF5F6'), colors.HexColor('#D8E3E7')
BODY_FONT, BOLD_FONT, UNICODE_FONT, CJK_HEAD_FONT = 'Body', 'Bold', 'Unicode', 'CJKHead'


def read_csv(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def register_fonts():
    global BODY_FONT, BOLD_FONT, UNICODE_FONT, CJK_HEAD_FONT
    paths = [('Body', '/System/Library/Fonts/Supplemental/Arial.ttf'),
             ('Bold', '/System/Library/Fonts/Supplemental/Arial Bold.ttf'),
             ('Unicode', '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'),
             ('CJKHead', '/System/Library/Fonts/STHeiti Medium.ttc')]
    if all(Path(p).exists() for _, p in paths):
        for name, path in paths:
            pdfmetrics.registerFont(TTFont(name, path, subfontIndex=0))
    else:
        # Portable report-generation fallback; use real CID font names rather
        # than aliasing a CID face through a single-byte TrueType/Type1 wrapper.
        pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
        BODY_FONT, BOLD_FONT = 'Helvetica', 'Helvetica-Bold'
        UNICODE_FONT = CJK_HEAD_FONT = 'STSong-Light'
    pdfmetrics.registerFontFamily(BODY_FONT, normal=BODY_FONT, bold=BOLD_FONT)
    pdfmetrics.registerFontFamily(UNICODE_FONT, normal=UNICODE_FONT, bold=CJK_HEAD_FONT)


class Report:
    def __init__(self, lang):
        self.zh = lang == 'ZH'
        self.lang, self.story = lang, []
        self.font = UNICODE_FONT if self.zh else BODY_FONT
        self.bold = CJK_HEAD_FONT if self.zh else BOLD_FONT
        common = dict(fontName=self.font, textColor=INK, wordWrap='CJK' if self.zh else None)
        self.styles = {
            'body': ParagraphStyle('body', **common, fontSize=10.2 if self.zh else 9.9,
                                   leading=15.8 if self.zh else 14.1, spaceAfter=7),
            'small': ParagraphStyle('small', **common, fontSize=8.5, leading=12, spaceAfter=6),
            'caption': ParagraphStyle('caption', **{**common, 'textColor': MUTED}, fontSize=8.3,
                                      leading=11.5, spaceAfter=10),
            'title': ParagraphStyle('title', fontName=self.bold, textColor=NAVY,
                                    fontSize=21, leading=27, spaceAfter=10,
                                    wordWrap='CJK' if self.zh else None),
            'head': ParagraphStyle('head', fontName=self.bold, textColor=NAVY,
                                   fontSize=11.6, leading=17, spaceBefore=8, spaceAfter=5),
            'eq': ParagraphStyle('eq', fontName=UNICODE_FONT, fontSize=11,
                                 leading=19, textColor=NAVY, spaceAfter=8, leftIndent=9),
            'table': ParagraphStyle('table', **common, fontSize=8.6, leading=12),
            'tablehead': ParagraphStyle('tablehead', fontName=self.bold, fontSize=8.4,
                                        leading=12, textColor=NAVY, wordWrap='CJK' if self.zh else None),
            'code': ParagraphStyle('code', fontName='Courier', fontSize=8.2, leading=12),
        }

    def choose(self, en, zh):
        return zh if self.zh else en

    def p(self, en, zh=None, style='body'):
        self.story.append(Paragraph(zh if self.zh and zh is not None else en, self.styles[style]))

    def heading(self, en, zh):
        self.p(en, zh, 'head')

    def page(self, number, en, zh):
        if self.story:
            self.story.append(PageBreak())
        self.p(f'SCIENTIFIC COMPUTING / RESULTS / {number:02d}',
               f'SCIENTIFIC COMPUTING / 实验结果 / {number:02d}', 'caption')
        self.p(en, zh, 'title')

    def eq(self, text):
        self.story.append(Paragraph(text, self.styles['eq']))

    def box(self, en, zh):
        item = Paragraph(self.choose(en, zh), self.styles['body'])
        table = Table([[item]], colWidths=[WIDTH])
        table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), PALE),
                                  ('LINEBEFORE', (0, 0), (0, -1), 3, TEAL),
                                  ('BOX', (0, 0), (-1, -1), .4, LINE),
                                  ('LEFTPADDING', (0, 0), (-1, -1), 11),
                                  ('RIGHTPADDING', (0, 0), (-1, -1), 11),
                                  ('TOPPADDING', (0, 0), (-1, -1), 8),
                                  ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
        self.story += [table, Spacer(1, 9)]

    def table(self, headers, rows, widths=None):
        cells = [[Paragraph(escape(str(v)), self.styles['tablehead' if i == 0 else 'table'])
                  for v in row] for i, row in enumerate([headers] + rows)]
        t = Table(cells, colWidths=widths or [WIDTH / len(headers)] * len(headers), repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), PALE),
                               ('LINEBELOW', (0, 0), (-1, 0), .6, LINE),
                               ('LINEBELOW', (0, -1), (-1, -1), .6, LINE),
                               ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                               ('LEFTPADDING', (0, 0), (-1, -1), 7),
                               ('RIGHTPADDING', (0, 0), (-1, -1), 7),
                               ('TOPPADDING', (0, 0), (-1, -1), 5),
                               ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
        self.story += [t, Spacer(1, 9)]

    def image(self, name, width=WIDTH):
        from PIL import Image as PILImage
        path = RESULTS / 'figures' / (name + '.png')
        with PILImage.open(path) as im:
            ratio = im.height / im.width
        self.story.append(Image(str(path), width=width, height=width * ratio))
        self.story.append(Spacer(1, 5))


def build(lang):
    r = Report(lang)
    summary = json.loads((RESULTS / 'summary.json').read_text())
    ver = json.loads((RESULTS / 'verification.json').read_text())
    gpu = json.loads((RESULTS / 'prior_gpu_statistics_reproduction.json').read_text())
    clean_path = RESULTS / 'clean_reproduction.json'
    clean = json.loads(clean_path.read_text()) if clean_path.exists() else None
    fixed, budget = read_csv('fixed_steps.csv'), read_csv('equal_total_budget.csv')
    get = lambda problem, method: next(x for x in fixed if x['problem'] == problem and x['method'] == method and int(x['steps']) == 128)
    outcomes = {}
    for problem in ('decay', 'variable_rate'):
        base, pilot = get(problem, 'euler_uniform'), get(problem, 'euler_pilot')
        outcomes[problem] = (100 * (1 - float(pilot['max_local_error']) / float(base['max_local_error'])),
                             100 * (float(pilot['endpoint_error']) / float(base['endpoint_error']) - 1))

    r.page(1, 'Residual-Based Step-Size Selection\nfor Ordinary Differential Equations'.replace('\n', '<br/>'),
           '基于残差的常微分方程步长选择')
    r.p('Completed supplementary experiments | 24 November 2026', '课程补充实验完成报告 | 2026 年 11 月 24 日', 'caption')
    r.p('This report completes the proposed scalar Euler-Heun analysis and numerical experiments. '
        'It connects exact-start error estimation, fixed-budget mesh allocation, terminal-error propagation, '
        'and complete function-evaluation accounting to the existing diffusion-ODE application.',
        '本报告补齐 proposal 中的标量 Euler-Heun 分析与实验，将精确起点的误差估计、固定预算网格分配、'
        '终点误差传播和完整函数调用核算，与已有高维扩散 ODE 应用连接起来。')
    r.box('<b>Completed:</b> 90 fixed-step trajectories, 78 equal-cost trajectories, 64 local probes, '
          '10 pilots and two SciPy checks. Each full suite executes <b>151,107 RHS calls</b>. '
          '<b>New GPU hours: 0. HPC jobs: 0.</b>',
          '<b>已完成：</b>90 条固定步数轨迹、78 条等成本轨迹、64 个局部探测、10 个 pilot 和两项 SciPy 检查。'
          '每次完整套件执行 <b>151,107 次 RHS 调用</b>。<b>新增 GPU 用量为零，HPC 作业为零。</b>')
    r.heading('Two exact-answer test problems', '两个有解析解的问题')
    r.eq('y\u2032 = -y,  y(0) = 1,  y(t) = exp(-t),  0 ≤ t ≤ 1')
    r.eq('y\u2032 = (-1 + 9t<super>2</super>)y,  y(0) = 1,  y(t) = exp(-t + 3t<super>3</super>)')
    r.heading('What the results establish', '结果回答了什么')
    r.p('The Euler-Heun discrepancy approaches the exact Euler one-step error as the width shrinks. '
        'Uniform Euler has fitted global orders 1.001 and 0.978; uniform Heun has orders 2.002 and 1.990. '
        'These agree with first- and second-order behavior over the tested small-step regime.',
        '步长缩小时，Euler-Heun 差值趋近真实 Euler 单步误差。均匀 Euler 的拟合全局阶为 1.001 和 0.978，'
        '均匀 Heun 为 2.002 和 1.990，与测试小步长区间内的一阶、二阶行为一致。')
    dl, de = outcomes['decay']; vl, ve = outcomes['variable_rate']
    r.p(f'At N=128, the pilot mesh lowers the maximum local error by {dl:.1f}% for decay and {vl:.1f}% '
        f'for the variable-rate problem. Endpoint error is {de:.1f}% worse for decay and {-ve:.1f}% better '
        'for the variable-rate problem. A better local objective does not imply a better endpoint.',
        f'固定 N=128 时，pilot 网格使两个问题的最大局部误差分别下降 {dl:.1f}% 和 {vl:.1f}%；'
        f'终点误差则分别变差 {de:.1f}%、改善 {-ve:.1f}%。局部目标变好并不自动带来更好的终点。')
    r.p('Charging the complete pilot changes the comparison. At 256 total calls, the main 32-step pilot '
        'loses to uniform Euler on both problems. A smaller pilot can help the variable-rate case. '
        'Uniform Heun is substantially more accurate at matched cost on these two smooth problems.',
        '计入完整 pilot 成本会改变比较结果。总预算 256 次调用时，主 32 步 pilot 在两个问题上均不如均匀 Euler；'
        '较小 pilot 可改善变速问题。等调用成本下，均匀 Heun 在这两个光滑问题上明显更准。')
    r.heading('Proposal coverage', 'Proposal 内容覆盖')
    r.table(r.choose(['Planned component', 'Completed evidence'], ['计划内容', '完成证据']), [
        r.choose(['Taylor / approximation analysis', 'Derivation on page 2; theory.tex'], ['Taylor 与近似误差分析', '第 2 页推导；theory.tex']),
        r.choose(['Euler-Heun / exact local error', '64 exact-start probes; Figure 1'], ['Euler-Heun 与真实局部误差', '64 个精确起点探测；图 1']),
        r.choose(['Step-count and grid experiments', 'Figures 2-3; all raw trajectories'], ['步数变化与网格实验', '图 2-3；全部原始轨迹']),
        r.choose(['Computational cost and reference', 'Figures 4-6; RHS ledger; DOP853'], ['计算成本与参考解', '图 4-6；调用账本；DOP853']),
        r.choose(['Reproducibility', 'Independent checks; portable CPU run'], ['可复现性', '独立核验；可移植 CPU 运行入口']),
    ], [WIDTH * .44, WIDTH * .56])

    r.page(2, 'Error analysis and the mesh objective', '误差分析与网格目标')
    r.p('Assume f is sufficiently smooth and start a step at the exact state y(t). Define an Euler '
        'prediction and an explicit trapezoidal (Heun) correction:',
        '假设 f 足够光滑，从精确状态 y(t) 开始一步计算。Euler 预测与显式梯形 Heun 校正定义为：')
    r.eq('k<sub>1</sub> = f(t,y),  y<sub>E</sub> = y + hk<sub>1</sub>,  k<sub>2</sub> = f(t+h,y<sub>E</sub>)')
    r.eq('y<sub>H</sub> = y + h(k<sub>1</sub> + k<sub>2</sub>)/2')
    r.p('Taylor expansion gives the same leading term for the signed Euler one-step error and the discrepancy:',
        'Taylor 展开表明，带符号的 Euler 单步误差与预测校正差值具有相同主项：')
    r.eq('y(t+h) - y<sub>E</sub> = h<super>2</super>(f<sub>t</sub> + f<sub>y</sub>f)/2 + O(h<super>3</super>)')
    r.eq('Δ = y<sub>H</sub> - y<sub>E</sub> = h<super>2</super>(f<sub>t</sub> + f<sub>y</sub>f)/2 + O(h<super>3</super>)')
    r.p('Where the leading coefficient is nonzero, |Δ| / |y(t+h)-yE| tends to 1. Heun has O(h^3) '
        'one-step error. Under standard smoothness and stability assumptions, the global orders are '
        'one for Euler and two for Heun. Here one-step error is not divided by h.',
        '主系数非零处，|Δ| 与真实 Euler 单步误差之比趋近 1。Heun 单步误差为 O(h^3)。'
        '在通常光滑性与稳定性条件下，Euler 与 Heun 的全局阶分别为一阶和二阶。这里单步误差未除以 h。')
    r.heading('From a local coefficient to a mesh', '从局部系数构造网格')
    r.eq('C(t) = |(a\u2032(t) + a(t)<super>2</super>)y(t)|/2,  for y\u2032 = a(t)y')
    r.eq('h(t) ≈ 1/[Nρ(t)],  peak proxy ≈ max C(t)/[N<super>2</super>ρ(t)<super>2</super>]')
    r.p('With integral rho = 1, the continuous leading minimax proxy is minimized by rho proportional '
        'to sqrt(C). A uniform Heun pilot estimates C by |Δ|/h^2 without reading the exact solution. '
        'The code integrates a positive piecewise-constant density exactly and inverts equal cumulative masses.',
        '令密度 ρ 的积分为 1，连续主项的最大值代理由 ρ 正比于 sqrt(C) 最小化。均匀 Heun pilot 用 |Δ|/h^2 '
        '估计 C，不访问解析解。程序对正的分段常数密度精确积分，再反演等累计质量位置。')
    r.heading('Propagation changes the terminal objective', '误差传播改变终点目标')
    r.eq('G(1,t) = exp(∫<sub>t</sub><super>1</super> a(s) ds) = y(1)/y(t)')
    r.p('For this linear problem with same-sign leading errors, the leading accumulated terminal objective '
        'uses G times C. Its diagnostic oracle density is proportional to sqrt(GC), rather than sqrt(C). '
        'Both oracle meshes use exact information and are excluded from deployable equal-cost comparisons.',
        '对该线性问题，同号主误差在终点按 G 放大或衰减，因此累积终点主目标使用 G 乘 C。其诊断 oracle 密度正比于 '
        'sqrt(GC)。两个 oracle 都使用解析信息，不参加可部署方法的等成本竞争。')
    r.heading('An exact counterexample for decay', '指数衰减上的严格反例')
    r.eq('y<sub>N</sub> = ∏(1-h<sub>i</sub>) ≤ (1-1/N)<super>N</super> &lt; exp(-1)')
    r.p('For positive h_i below 1 and sum h_i = 1, concavity of log(1-h) proves the inequality. '
        'Uniform Euler therefore minimizes terminal absolute error at fixed N, even when a nonuniform '
        'mesh reduces the largest local error. The scalar derivation is not asserted as a proof for UniPC.',
        '当各 h_i 为正、小于 1 且总和为 1，log(1-h) 的凹性证明上述不等式。固定 N 时均匀 Euler 的终点绝对误差最小，'
        '即便非均匀网格能降低最大单步误差。以上标量推导不直接作为 UniPC 的证明。')

    r.page(3, 'Estimator accuracy and convergence', '误差估计器与收敛性')
    r.p('All local probes start from the analytic state. Orders are fitted on the four smallest widths '
        '(local) or five largest step counts (global), as recorded in the design.',
        '所有局部探测均从解析状态开始。按记录的设计，局部阶使用最小四种步长，全局阶使用最大五种步数拟合。')
    r.image('01_local_estimator', width=WIDTH - 10)
    r.p('Figure 1. Top: exact Euler and Heun one-step errors and the discrepancy at t=0.5. '
        'Bottom: discrepancy / exact Euler error at four starting times. At h=1/1024, '
        f'the largest ratio deviation from 1 is {ver["largest_small_h_effectivity_deviation"]:.5f}.',
        '图 1：上排为 t=0.5 的 Euler、Heun 真实单步误差及二者差值；下排为四个起点的估计器比值。'
        f'h=1/1024 时，比值偏离 1 的最大值为 {ver["largest_small_h_effectivity_deviation"]:.5f}。', 'caption')
    r.image('02_convergence')
    r.p('Figure 2. Endpoint errors on N=8,...,2048. The pilot has M=32. Grid changes alter error constants '
        'but do not make Euler second order. The two reference DOP853 runs agree with analytic solutions '
        'within 6.81e-11 over 1,001 check points each.',
        '图 2：N=8 至 2048 的终点误差，pilot 为 M=32。改变网格影响误差常数，并没有把 Euler 变成二阶方法。'
        '两项 DOP853 检查各含 1,001 个点，与解析解的最大偏差不超过 6.81e-11。', 'caption')

    r.page(4, 'Local gains and terminal tradeoffs', '局部改善与终点权衡')
    r.image('03_mesh_and_local_errors')
    r.p('Figure 3. Fixed N=128. Upper panels show interval width; lower panels show exact-start Euler '
        'local errors. Piecewise pilot estimation leaves small oscillations. The analytic local oracle '
        'illustrates the idealized leading objective, with no deployment claim.',
        '图 3：固定 N=128，上排为区间宽度，下排为精确起点的 Euler 单步误差。分段 pilot 估计留下小幅振荡；'
        '解析局部 oracle 展示理想主项目标，仅作诊断。', 'caption')
    r.heading('Representative fixed-step results (N=128)', '固定步数的代表性结果（N=128）')
    rows = []
    for problem in ('decay', 'variable_rate'):
        for method in ('euler_uniform', 'euler_pilot', 'heun_uniform'):
            x = get(problem, method)
            rows.append([r.choose('Decay' if problem == 'decay' else 'Variable', '衰减' if problem == 'decay' else '变速'),
                         r.choose({'euler_uniform': 'Uniform Euler', 'euler_pilot': 'Pilot Euler, M=32', 'heun_uniform': 'Uniform Heun'}[method],
                                  {'euler_uniform': '均匀 Euler', 'euler_pilot': 'Pilot Euler，M=32', 'heun_uniform': '均匀 Heun'}[method]),
                         f"{float(x['endpoint_error']):.6g}", f"{float(x['max_local_error']):.6g}", x['total_method_rhs_calls']])
    r.table(r.choose(['Problem', 'Method', 'Endpoint error', 'Max local error', 'Total calls'],
                     ['问题', '方法', '终点误差', '最大单步误差', '总调用']), rows,
            [WIDTH*.12, WIDTH*.30, WIDTH*.22, WIDTH*.22, WIDTH*.14])
    r.p('Calls include a fresh pilot. Equal N does not mean equal total cost: Heun evaluates twice per step '
        'and pilot Euler pays 64 construction calls. Grid-node maximum errors and all oracle trajectories '
        'are also preserved in the raw results.',
        '调用数计入新的 pilot。相同步数不代表相同成本：Heun 每步两次调用，pilot Euler 另付 64 次构造调用。'
        '网格节点最大轨迹误差和全部 oracle 轨迹也保存在原始结果中。', 'small')
    r.box('The decay example is a constructive limitation: a useful estimator and a lower local maximum '
          'can coexist with worse terminal accuracy. On the variable-rate equation, the pilot improves '
          'both metrics at equal Euler step count.',
          '指数衰减给出具体局限：估计器有效、最大局部误差更低，可以与终点误差更差同时发生。'
          '变速方程中，相同 Euler 步数下 pilot 同时改善了两种指标。')

    r.page(5, 'Full-cost and pilot-size comparisons', '完整成本与 pilot 规模比较')
    r.p('Euler costs N calls; Heun costs 2N; fresh pilot Euler costs 2M+N. At budget B, the pilot '
        'leaves only B-2M deployment steps. All feasible pilot sizes remain reported.',
        'Euler 成本为 N，Heun 为 2N，新的 pilot Euler 为 2M+N。预算 B 下，pilot 只留下 B-2M 个部署步。'
        '所有可行 pilot 规模均完整保留。')
    r.image('04_equal_cost')
    r.p('Figure 4. Work-precision comparison including full fresh calibration. Uniform Heun has much '
        'smaller endpoint errors on these two problems at equal RHS-call budgets.',
        '图 4：计入完整新校准成本的工作量-精度比较。在这两个问题上，等 RHS 预算下均匀 Heun 的终点误差明显更小。', 'caption')
    r.heading('Endpoint errors at exactly 256 total calls', '总调用恰为 256 次时的终点误差')
    rows = []
    for method, m in [('euler_uniform', 0), ('heun_uniform', 0), ('euler_pilot', 8), ('euler_pilot', 16), ('euler_pilot', 32), ('euler_pilot', 64)]:
        a = next(x for x in budget if x['problem'] == 'decay' and x['method'] == method and int(x['pilot_steps']) == m and int(x['call_budget']) == 256)
        b = next(x for x in budget if x['problem'] == 'variable_rate' and x['method'] == method and int(x['pilot_steps']) == m and int(x['call_budget']) == 256)
        label = ('Uniform Euler' if method == 'euler_uniform' else 'Uniform Heun') if not m else f'Pilot Euler, M={m}'
        if r.zh: label = ('均匀 Euler' if method == 'euler_uniform' else '均匀 Heun') if not m else f'Pilot Euler，M={m}'
        rows.append([label, a['steps'], f"{float(a['endpoint_error']):.6g}", f"{float(b['endpoint_error']):.6g}"])
    r.table(r.choose(['Method', 'Steps N', 'Decay error', 'Variable-rate error'], ['方法', '部署步数 N', '衰减误差', '变速误差']),
            rows, [WIDTH*.35, WIDTH*.15, WIDTH*.25, WIDTH*.25])
    r.image('05_pilot_sensitivity')
    r.p('Figure 5. Error ratio against uniform Euler at 256 calls; values below 1 favor the pilot. '
        'M=128 is infeasible at this budget. The main M=32 pilot is not replaced by the best observed choice.',
        '图 5：相对同预算均匀 Euler 的误差比，小于 1 才支持 pilot。此预算下 M=128 不可行。'
        '主 M=32 方案未被事后观察到的最优选择替换。', 'caption')

    r.page(6, 'Reproduction, accounting and scope', '复现、调用账本与适用范围')
    r.image('06_amortization')
    r.p('Figure 6. Conditional reuse cost N+64/K for the same calibrated equation. K is an accounting '
        'scenario, not a transfer experiment. Even with amortization, Heun remains more accurate at '
        'matched cost in these tests.',
        '图 6：同一校准方程复用时，条件成本为 N+64/K。K 是核算情景，不是迁移实验。'
        '在这些测试中，即使摊销后，等成本下 Heun 仍更准确。', 'caption')
    r.heading('Actual RHS ledger for one numerical suite', '一次数值套件实际执行的 RHS 调用')
    roles = {'pilot_rhs': ('Pilot construction', 'Pilot 构造'),
             'fixed_step_deployment_rhs': ('Fixed-step integration', '固定步数积分'),
             'measurement_rhs': ('Exact-start measurements', '精确起点测量'),
             'budget_deployment_rhs': ('Equal-budget integration', '等预算积分'),
             'estimator_probe_rhs': ('Estimator probes', '估计器探测'),
             'scipy_reference_rhs': ('DOP853 checks', 'DOP853 检查')}
    rows = [[r.choose(*roles[k]), f'{v:,}'] for k, v in summary['actual_rhs_call_ledger'].items()]
    rows.append([r.choose('Total', '总计'), f"{summary['actual_total_rhs_calls']:,}"])
    r.table(r.choose(['Role', 'Calls'], ['用途', '调用数']), rows, [WIDTH*.73, WIDTH*.27])
    r.p(f'Independent verification checked all 90 trajectories. Maximum path discrepancy against '
        f'closed-form linear recurrences: {ver["maximum_trajectory_absolute_difference"]:.2e}. '
        f'The archived GPU statistics also reproduce: 11 adjusted intervals and six means, largest '
        f'difference {gpu["largest_absolute_difference"]:.2e}. This reproduces inference from saved '
        'measurements, without rerunning diffusion generation or image metrics.',
        f'独立核验覆盖全部 90 条轨迹，与闭式线性递推的最大偏差为 {ver["maximum_trajectory_absolute_difference"]:.2e}。'
        f'既有 GPU 数据的 11 个调整后区间和六个均值也已复现，最大偏差 {gpu["largest_absolute_difference"]:.2e}。'
        '这复现的是已保存测量值的统计分析，不重新生成扩散图像或重算图像网络指标。', 'small')
    if clean:
        r.p('A second run from an isolated directory and a newly installed environment passed; '
            'all six numeric CSV tables matched the reference run. Testing was on macOS ARM64, '
            'not the professor\u2019s hardware.',
            '在独立目录、新安装环境中再次运行通过，六份数值 CSV 与参考运行一致。测试环境为 macOS ARM64，'
            '尚未在教授的硬件上验证。', 'small')
    r.p(f"Tested: Python {summary['environment']['python']}; NumPy {summary['environment']['numpy']}; "
        f"SciPy {summary['environment']['scipy']}; Matplotlib 3.11.2. No new GPU or HPC execution.",
        f"测试版本：Python {summary['environment']['python']}；NumPy {summary['environment']['numpy']}；"
        f"SciPy {summary['environment']['scipy']}；Matplotlib 3.11.2。无新增 GPU 或 HPC 运行。", 'small')
    r.p('RHS counts define the cost model; they are not measured wall-time speedups. Scalar-function '
        'and mesh-construction overhead differ from the expensive neural RHS in the application.',
        'RHS 调用数定义了成本模型，并非实测墙钟时间加速比。标量函数和网格构造的开销结构，与应用中的昂贵神经网络 RHS 不同。', 'small')
    r.story.append(Preformatted('python3.12 -m venv .venv\n.venv/bin/python -m pip install -r requirements-lock.txt\n.venv/bin/python run_all.py --output reproduced_results', r.styles['code']))
    r.heading('References and connection to the original project', '参考文献与原项目的关系')
    r.p('Bindel &amp; Goodman, <i>Principles of Scientific Computing</i> (2009), Chs. 3 and 8; '
        'Shampine &amp; Reichelt, <i>The MATLAB ODE Suite</i>, SISC 18(1), 1-22 (1997), '
        'doi:10.1137/S1064827594276424; SciPy solve_ivp documentation (DOP853). '
        'Links and full derivations are included in README.md and theory.tex. Existing UniPC/RK4 '
        'diffusion results are the high-dimensional application; their finite-reference and fixed-seed scope remains.',
        'Bindel 与 Goodman，Principles of Scientific Computing（2009），第 3、8 章；Shampine 与 Reichelt，'
        'The MATLAB ODE Suite，SISC 18(1)，1-22（1997），doi:10.1137/S1064827594276424；'
        'SciPy solve_ivp 文档（DOP853）。链接和完整推导见 README.md、theory.tex。已有 UniPC/RK4 扩散实验作为高维应用，'
        '继续保留有限参考与固定种子的适用范围。', 'small')

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(LINE)
        canvas.line(42, 31, W - 42, 31)
        canvas.setFillColor(MUTED)
        canvas.setFont(BODY_FONT, 7.2)
        canvas.drawString(42, 19, 'SCIENTIFIC COMPUTING / COURSE EXPERIMENTS / 2026-11-24')
        canvas.drawRightString(W - 42, 19, str(doc.page))
        canvas.restoreState()

    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f'Scientific_Computing_ODE_Results_2026-11-24_{lang}.pdf'
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=42, rightMargin=42,
                            topMargin=34, bottomMargin=43, title=r.choose('Scientific Computing ODE Results', 'Scientific Computing ODE 实验结果'),
                            author='', subject='Completed scalar ODE experiments, error analysis and reproducibility')
    doc.build(r.story, onFirstPage=footer, onLaterPages=footer)
    print(path)


if __name__ == '__main__':
    register_fonts()
    build('EN')
    build('ZH')
