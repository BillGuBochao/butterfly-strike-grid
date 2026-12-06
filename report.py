"""Build the four-page research note from the saved simulation output."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import get_data_path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import fitz
import experiment as sim

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
target=OUT/'Strike_Grid_Research.pdf'
# Bundled TrueType fonts make layout independent of system font directories.
font_dir = Path(get_data_path()) / 'fonts' / 'ttf'
for name, filename in (
        ('Body', 'STIXGeneral.ttf'), ('BodyB', 'STIXGeneralBol.ttf'),
        ('Sans', 'DejaVuSans.ttf'), ('SansB', 'DejaVuSans-Bold.ttf')):
    pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyB')
pdfmetrics.registerFontFamily('Sans',normal='Sans',bold='SansB')
ink='#142F3A'; grey='#485F67'; teal='#006E65'; rule='#CDD8D9'; pale='#E9F3F1'
W,H=612,792
L,R=47,565
wide=R-L
raw=OUT/'_base.pdf'
c=canvas.Canvas(str(raw),pagesize=(W,H),pageCompression=1)
figures=[]
s=pd.read_csv(OUT/'summary.csv')
d=pd.read_csv(OUT/'discrete_summary.csv').set_index('grid')
wings=pd.read_csv(OUT/'wings_summary.csv').set_index(['grid','half_width_dollars'])
main=s.query("noise==.1 and width==2.5 and mode!='hard'").set_index('grid')
def color(hexval): return HexColor(hexval)
def p(t,y,sz=11.9,leading=15.8,font='Body',col=ink,x=L,width=wide,align=TA_LEFT):
    st=ParagraphStyle('x',fontName=font,fontSize=sz,leading=leading,textColor=color(col),alignment=align,
                      spaceBefore=0,spaceAfter=0,splitLongWords=False)
    para=Paragraph(t,st)
    _,hh=para.wrap(width,1000)
    if y+hh>744: raise RuntimeError(f'Overflow {y+hh:.1f}: {t[:35]}')
    para.drawOn(c,x,H-y-hh)
    return y+hh
def line(y,shade=rule):
    c.setStrokeColor(color(shade));c.setLineWidth(.6);c.line(L,H-y,R,H-y)
def head(page,topic):
    p('QUANTITATIVE FINANCE RESEARCH NOTE',26,8,10,'SansB',teal)
    p(topic,26,8,10,'Sans',grey,align=TA_RIGHT)
    line(44)
    line(753);pfoot('Strike-grid sensitivity  /  Synthetic European calls',L,771)
    pfoot(f'December 2026     ·     {page} / 4',R,771,True)
def pfoot(t,x,y,right=False):
    c.setFillColor(color(grey));c.setFont('Sans',8.1)
    (c.drawRightString if right else c.drawString)(x,H-y,t)
def h(t,y):return p(t,y,25,29,'BodyB')+8
def h2(t,y):return p(t,y,13,17,'SansB',teal)+5
def small(t,y):return p(t,y,9,12.4,'Sans',grey)
def table(y,headers,rows,widths,fontsize=9.8,vals_font='Sans',highlight=None):
    widths=np.asarray(widths,dtype=float); widths*=wide/widths.sum()
    xx=np.r_[L,L+np.cumsum(widths)]
    for i,txt in enumerate(headers):
        p(txt,y+5,8.65,11,'SansB',grey,x=xx[i]+4,width=widths[i]-8,align=TA_LEFT if i==0 else TA_RIGHT)
    row_y=y+30;line(row_y,teal)
    for j,vals in enumerate(rows):
        if j==highlight:
            c.setFillColor(color(pale));c.rect(L,H-row_y-20,wide,20,fill=1,stroke=0)
        for i,txt in enumerate(vals):
            p(str(txt),row_y+3.1,fontsize,13,vals_font,ink,x=xx[i]+4,width=widths[i]-8,align=TA_LEFT if i==0 else TA_RIGHT)
        row_y+=20;line(row_y)
    return row_y+6
def fig(name,y,hgt,page):
    figures.append((page-1,fitz.Rect(L,y,R,y+hgt),OUT/(name+'.pdf')))
    return y+hgt
def end(y):
    if y>744:raise ValueError(y)
    print('page bottom',round(y,1))
    c.showPage()
def val(x,n): return f'{x:.{n}f}'
def linked(txt,url):return f'<link href="{url}" color="{teal}"><u>{txt}</u></link>'

head(1,'Results')
y=p('Can no-arbitrage checks miss<br/>violations between strikes?',62,30,32.5,'BodyB')+12
y=p('Yes. On 120 simulated option chains, every fit passed all five curvature checks spaced $10 apart. Yet every fit assigned a negative price to a $1-wing butterfly somewhere between checks. The median size of the largest such credit was <b>6.86¢ per share</b>.',y,13.2,17.4)+16
y=h2('What changed as the strike grid got denser?',y)
rows=[]
for grid,r in main.sort_index().iterrows():
    rows.append(['None' if grid==0 else str(grid),'—' if grid==0 else f'${40/(grid-1):g}',
                 val(r.price_rmse_cents_median,2),val(r.iv_rmse_pp_median,3),
                 val(r.butterfly_credit_cents_median,2),f'{int(r.butterfly_over_1cent_count)} / 120'])
y=table(y,['Check<br/>strikes','Strike<br/>spacing','Price RMSE<br/>(¢/share)','IV RMSE<br/>(vol. pts)','Largest $1-wing<br/>credit (¢/share)','Draws with<br/>credit &gt;1¢'],rows,[55,70,83,78,125,107],highlight=4)
y=small('RMSEs and largest credits are medians across 120 draws. A volatility point is one percentage point of annualized volatility. A credit is the magnitude of the most negative audited butterfly price, or zero if all prices are nonnegative.',y)+5
y=fig('grid_sensitivity',y,197,1)+3
y=p('<b>33 was the coarsest tested curvature grid with zero one-cent breaches.</b> At $1.25 spacing the largest $1-wing credit across all 120 draws was 0.619¢. Negative curvature persisted in every draw, even at 129 checks. The median share of audited strikes with negative curvature fell from 31.0% with five checks to 3.2% with 129.',y,11.8,15.3)
end(y)

head(2,'A worked example')
y=h('What did the five checks miss?',66)
y=p('The two fits below use the same 20 quotes and the same model. Each dot is a strike where curvature was checked during fitting. The dashed curve is the known curvature of the clean option prices. Any fitted curve below zero violates strike convexity locally.',y)+9
y=fig('example_curvature',y,210,2)+4
y=small('Figure 2. The quote draw (seed index 92) was chosen because its worst five-check curvature violation was closest to the median across the 120 draws. Both fits passed every curvature check on their own grids.',y)+16
y=h2('One butterfly, priced three ways',y)
y=p('Buy one call at $114, sell two at $115, and buy one at $116. The payoff at expiration is always at least zero. The portfolio costs C(114) − 2C(115) + C(116) today. A negative result means that the model prices this nonnegative payoff at an upfront credit.',y)+6
k=np.array([114.,115.,116.])
wdf=pd.read_csv(OUT/'weights.csv').query("noise==.1 and width==2.5 and mode=='soft' and seed==92")
rows=[]
for label,grid in [('Clean prices',0),('Five checks',5),('65 checks',65)]:
    prices=sim.truth(k) if not grid else sim.bs(k,.25)+sim.features(k,2.5)@wdf[wdf.grid==grid].filter(regex='^w[0-9]').values[0]
    cost=100*(prices[0]-2*prices[1]+prices[2])
    rows.append([label,*[f'${p:.4f}' for p in prices],f'{cost:+.2f}¢'.replace('-','−')])
y=table(y,['Curve','Call at $114','Call at $115','Call at $116','Butterfly cost<br/>(¢/share)'],rows,[105,95,95,95,128],highlight=1)
y=p('With five checks, the model prices the middle call within a fifth of a cent of its true price. The errors on the two outer calls are enough to turn a positive 1.05¢ spread into a <b>6.76¢ credit</b>. A price-error metric alone does not reveal that sign change.',y+5)+12
y=h2('Why a narrow dip can disappear in a wider spread',y)
y=p('The butterfly price is a weighted average of local curvature, multiplied by the squared wing width. Positive curvature on either side can outweigh a short negative patch. This explains how the 65-check curve can dip below zero while giving a positive price to the $114/$115/$116 butterfly.',y)
end(y)

head(3,'Sensitivity and interpretation')
y=h('What determines the cutoff?',65)
y=h2('1. The rule enforced on the grid',y)
y=p('The main experiment checks the derivative C″ at each strike. A second experiment literally applied the three-price rule to every adjacent triple of grid strikes. Both use the same quotes and price model. The table counts draws with a $1-wing credit above one cent. Each outer strike is $1 from the middle.',y)+3
rows=[]
for grid in (5,17,33,65):
    r=main.loc[grid];b=d.loc[grid]
    rows.append([str(grid),f'${40/(grid-1):g}',f'{int(r.butterfly_over_1cent_count)} / 120',f'{int(b.butterfly_over_1cent_count)} / 120',
                 f'{b.butterfly_credit_cents_median:.3f}¢' if b.butterfly_credit_cents_median>.001 else '<0.001¢'])
y=table(y,['Grid<br/>strikes','Spacing','Pointwise<br/>curvature rule','Adjacent-price<br/>rule','Median credit,<br/>adjacent-price rule'],rows,[65,68,108,125,152])
y=p('With five strikes, all three broad butterflies already had nonnegative prices in every unconstrained fit, so these checks changed none of the fits. With 33 strikes, all adjacent training butterflies passed, but 11 draws still had a $1-wing credit above one cent. With 65 strikes that count fell to zero.',y+3)+13
y=h2('2. The size of the butterfly used in the audit',y)
rows=[]
for grid in (17,33,65,129):
    rows.append([str(grid),*[f'{int(wings.loc[(grid,hw)].over_1_cent)} / 120' for hw in (.25,.50,1.,2.50)]])
y=table(y,['Curvature<br/>checks','$0.25 wings','$0.50 wings','$1 wings','$2.50 wings'],rows,[106,103,103,103,103])
y=small('Entries count draws whose largest credit exceeds one cent. At 129 checks, all 120 draws still had a detectable credit on $0.25 wings, with a maximum of just 0.00195¢ per share. No negative price was found for the three wider wings at that grid size.',y)+14
y=h2('3. Noise and model smoothness',y)
y=p('At 17 curvature checks, the count above one cent on $1 wings was 35/120 with 3¢ quote noise, 115/120 with 10¢ noise, and 119/120 with 20¢ noise. Widening the network’s Gaussian units from $2.50 to $4 at the same 10¢ noise reduced the count from 115/120 to 0/120. All four scenarios had zero one-cent breaches at 33 curvature checks.',y)+12
y=p('<b>Interpretation.</b> A spacing limit only has meaning alongside a pricing rule, a model smoothness, a spread width, and an acceptable dollar error. With zero breaches in 120 independent draws, the two-sided exact 95% binomial upper bound is 3.03% for the breach probability in that simulation scenario.',y)
y=p('<b>A spacing bound.</b> Let m be the smallest checked curvature. If curvature changes by at most L per dollar and adjacent checks are Δ apart, then every strike has curvature at least m − LΔ/2. Its nearest checked strike is within Δ/2. Thus m ≥ LΔ/2 would certify convexity throughout the checked interval.',y+8,11.6,14.5)
end(y)

head(4,'Methods and sources')
y=h('How the simulation was run',62)
y=h2('Data and model',y)
y=p('Each synthetic chain contains 20 equally spaced European call strikes from $80 to $120. Spot and forward are $100, rates and dividends are zero, and time to expiration is 0.25 years. The clean price is the equal-weight average of Black–Scholes calls at 15% and 35% volatility. This mixture has a non-flat implied-volatility smile and a convex price curve. Training prices receive independent, zero-mean Gaussian noise with 10¢ standard deviation in the primary scenario. Scoring uses the clean curve.',y)+5
y=p('A 25%-volatility Black–Scholes prior is corrected by a single layer of 25 Gaussian radial basis units. Their centers are fixed at $76, $78, …, $124. Their width is $2.50 in the primary scenario. Only their output weights are fitted. This turns training into a convex optimization problem and removes random initialization as a competing explanation.',y)+8
y=h2('Training, pairing, and scoring',y)
y=p('For weights w the loss is ½ mean squared quote error + ½ × 0.0001 × Σw² + 10 × mean[max(0, −C″)] over the check strikes. We also solve the exact node-constrained problem and an unpenalized baseline with the same ridge. The finite penalty equals the exact solution on every primary fit. In the 20¢ noise scenario four of 120 fits with 129 checks violated the node tolerance under the soft penalty.',y)+4
y=p('The nested grids include both endpoints. Each setting reuses the same 120 independent noise vectors, scaled for the noise scenario. We audit analytic curvature at 4,096 midpoint strikes disjoint from training checks; a failure is C″ &lt; −0.000001 per dollar. For each spread width, another 4,096 centers keep both wings in bounds. Price RMSE uses the full strike interval. IV RMSE uses 401 midpoint strikes and Black–Scholes inversion. All primary IVs were valid. The 20¢ sensitivity produced 94 invalid pointwise inversions across 720 soft fits; those points are excluded only from IV RMSE.',y)+4
y=p('From five to 65 checks, all 120 primary draws improved in price RMSE. The median paired improvement was 1.64¢ (95% paired percentile bootstrap interval 1.39–1.86¢, 5,000 resamples). Increasing the audit to 32,768 midpoints plus endpoints changed none of the 840 primary curvature-failure or one-cent classifications. Independent verification recovered a maximum primal–dual objective gap below 3 × 10<super>−13</super> across 6,240 primary and sensitivity fit records.',y)+9
y=h2('Scope and relationship to the paper',y)
y=p('Ackerer, Tagasovska and Vatter use a neural correction to total implied variance and soft penalties on a grid in moneyness and maturity. Here the correction acts directly on call prices at one expiration to isolate strike spacing. The evidence covers one synthetic price family, one strike range, and the curve shapes tested. Calendar spreads, live bid–ask costs, and executable profits lie outside the experiment.',y)+8
y=small('Sources: '+linked('Ackerer, Tagasovska &amp; Vatter, Deep Smoothing of the Implied Volatility Surface','https://arxiv.org/pdf/1906.05065')+', NeurIPS 2020, §§3.1–3.2 and Appendix A.3. '+linked('Gatheral &amp; Jacquier, Arbitrage-free SVI volatility surfaces','https://arxiv.org/abs/1204.0646')+', §2.2. The numerical results in this note come from the accompanying simulation.',y)
end(y)
c.save()
with fitz.open(raw) as document:
    for page,rect,path in figures:
        with fitz.open(path) as chart:
            document[page].show_pdf_page(rect,chart,0)
    document.set_metadata(dict(title='Can no-arbitrage checks miss violations between strikes?',subject='One-expiration simulation of option-price convexity and strike-grid spacing'))
    document.save(target,garbage=4,deflate=True)
raw.unlink()
