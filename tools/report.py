"""Generate the two-page report from packaged data, without the simulator."""
from pathlib import Path
import hashlib
import math
from matplotlib.image import imread
import csv
import json
import os
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.benchmark_summary import summary
FIG = ROOT / "figures"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / "mpl"))
import matplotlib as mpl
mpl.use("Agg")
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, Circle, Ellipse, FancyArrowPatch
from matplotlib.font_manager import fontManager

W, H = 595.2, 841.92
INK, NAVY, STEEL = "#102941", "#091A2C", "#415D72"
TEAL, MINT, RUST = "#006E69", "#65E3D0", "#AF481D"
LINE, PALE, GREEN = "#C7D6DF", "#F0F5F7", "#E1F4F0"
WHITE = "#FFFFFF"
FONT = "Lato" if any(f.name == "Lato" for f in fontManager.ttflist) else "DejaVu Sans"
mpl.rcParams.update({"font.family": FONT, "pdf.fonttype": 42, "axes.unicode_minus": True})
METADATA = {"Title": "Perturb · Ray-trace · Invert | 300 kV transmission electron microscope | Challenge 2.04",
            "CreationDate": None, "ModDate": None}


class Page:
    """A4 vector drawing, in points measured from the top left."""
    def __init__(self):
        self.fig = Figure(figsize=(W/72, H/72), facecolor=WHITE)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.axis("off")

    def box(self, x, y, w, h, color, edge="none", lw=.65):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, lw=lw))

    def text(self, x, y, s, size=11, c=INK, bold=False, align="left"):
        self.ax.text(x, y, s, color=c, fontsize=size * (1 if FONT == "Lato" else .91),
                     va="center", ha=align, weight="bold" if bold else "normal", zorder=8)

    def path(self, pts, c=STEEL, lw=1.2, style="-"):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, c=c, lw=lw, ls=style, solid_capstyle="round", zorder=3)

    def arrow(self, x, y, u, v, c=STEEL, lw=1.45):
        self.ax.add_patch(FancyArrowPatch((x, y), (u, v), arrowstyle="-|>", mutation_scale=10,
                                         color=c, lw=lw, shrinkA=0, shrinkB=0, zorder=4))

    def circle(self, x, y, r, face, edge="none", lw=1):
        self.ax.add_patch(Circle((x, y), r, facecolor=face, edgecolor=edge, lw=lw, zorder=5))

    def header(self, group, title, caption):
        self.box(0, 0, W, 104, NAVY)
        self.text(33, 23, "CHALLENGE  2.04      /      TITAN 3217 DIGITAL TWIN", 10.1, MINT, True)
        self.text(562, 23, group, 10.1, MINT, True, "right")
        self.text(32, 58, title, 26.5, WHITE, True)
        self.text(33, 86, caption, 11.4, "#DDEAF1")

    def footer(self, content, tag):
        self.path([(33, 801), (562, 801)], LINE, .75)
        self.text(33, 819, content, 9.2, STEEL)
        self.text(562, 819, tag, 9.2, TEAL, True, "right")

    def rays(self, x, y, c=INK):
        # A magnetic lens bends three rays towards a focus.
        self.path([(x-26, y), (x+26, y)], "#859DAD", .75, "--")
        self.ax.add_patch(Ellipse((x-5, y), 10, 39, fc="#C4DEE8", ec=c, lw=1.1))
        for k in (-1, 1):
            self.path([(x-26, y+k*12), (x-5, y+k*12), (x+24, y-k*5)], c, 1.5)
        self.circle(x+15.5, y, 2.5, RUST)

    def network(self, x, y):
        layers = [[(x-22, y+k*12) for k in (-1, 0, 1)],
                  [(x, y+k*11) for k in (-1.5, -.5, .5, 1.5)],
                  [(x+22, y+k*8) for k in (-1, 1)]]
        for left, right in zip(layers, layers[1:]):
            for a in left:
                for b in right:
                    self.path([a, b], "#54A8A2", .85)
        for layer in layers:
            for a, b in layer:
                self.circle(a, b, 3.2, TEAL, WHITE, .65)

    def frames(self, x, y):
        for d in (10, 5, 0):
            self.box(x-22+d, y-18-d, 40, 36, INK, WHITE, 1.2)
        for r, color in [(11, "#194861"), (8, "#267E91"), (5.5, MINT), (3.2, WHITE)]:
            self.circle(x+1, y-2, r, color)

    def fit(self, x, y, c):
        self.path([(x-22, y-16), (x-22, y+16), (x+22, y+16)], STEEL, 1)
        self.path([(x-17, y+11), (x+18, y-12)], c, 1.65)
        for u, v in ((-14, 6), (-5, 7), (0, -1), (10, -5), (15, -13)):
            self.circle(x+u, y+v, 2.45, WHITE, c, 1.1)


def section(p,y,title,note=''):
    p.text(33,y,title,16,INK,True)
    p.text(562,y,note,9.3,TEAL,True,"right")


def table(p,top,labels,xs,rows,*,height=21,highlight=None,size=10.6):
    p.box(33,top,529,height,NAVY)
    for j,row in enumerate([labels]+rows):
        y=top+j*height
        focus=j>0 and j-1==highlight
        if j: p.box(33,y,529,height,GREEN if focus else PALE if j%2 else WHITE)
        for k,(x,cell) in enumerate(zip(xs,row)):
            p.text(x,y+height/2,cell,9.6 if not j else size,
                   WHITE if not j else TEAL if focus else INK,not j or focus or k==0,
                   "left" if k==0 else "right")


def signed(v):
    return "≈0" if abs(v)<.00005 else f"{v:+.4f}".replace("-", "−")


def ci(row,paired=False):
    a,b=row['ci95']
    if paired and max(abs(a),abs(b))<.00005:
        return "within ±0.0001"
    return f"[{signed(a)}, {signed(b)}]" if paired else f"[{a:.3f}, {b:.3f}]"


def methods(stats):
    return {(r['frames'],r['method']):r for r in stats['diagnostics']['scores']}


def comparison(stats,n,arm,ref,reference_frames=None):
    row,=[r for r in stats['diagnostics']['differences']
           if (r['frames'],r['method'],r['base'],r['base_frames'])==
              (n,arm,ref,reference_frames or n)]
    return row


def scheme(p,stats):
    p.box(0,171,W,119,PALE)
    p.rays(68,218)
    p.text(68,254,'Perturb',10.8,INK,True,'center')
    p.path([(101,218),(110,218),(110,196)])
    p.path([(110,218),(110,240)])
    for y,c,s in [(196,TEAL,'Measure'),(240,RUST,'Ray-trace')]:
        p.arrow(110,y,124,y)
        p.box(128,y-12,79,24,WHITE,LINE)
        p.text(167,y,s,11.1,c,True,'center')
        p.path([(207,y),(223,y),(223,218)],c)
    p.arrow(223,218,238,218)
    p.circle(255,218,14,WHITE,LINE,1)
    p.text(255,217,'−',17,INK,True,'center')
    p.text(255,254,'Residuals',10.7,INK,True,'center')
    p.arrow(269,218,310,218)
    p.fit(342,217,TEAL)
    p.text(342,254,'Fit jointly',10.7,INK,True,'center')
    p.path([(342,264),(342,277),(274,277)],TEAL)
    p.text(206,277,'Plan informative tilts',10.2,TEAL,True,'center')
    p.path([(142,277),(68,277)],TEAL)
    p.arrow(68,277,68,263,TEAL)
    p.path([(387,185),(387,275)],LINE,1)
    p.text(402,190,'Acquisition sequence',11.4,TEAL,True)
    p.text(402,207,'L3 · Seed 801 · 140 frames',10.3,STEEL)
    for i,(name,count) in enumerate([('Current',20),('Beam',66),('Au {200}',13),('Tilt',10),('Grating',21),('Reversal',10)]):
        x=402+82*(i%2)
        y=227+20*(i//2)
        p.text(x,y,str(count),10.6,TEAL,True)
        p.text(x+17,y,name,10.2)
        if i%2==0:
            p.arrow(x+61,y,x+73,y,TEAL,.95)


def spot_data():
    op=json.loads((FIG/'operation.json').read_text())
    data=json.loads((FIG/'spot_data.json').read_text())
    assert data['seed']==op['seed']==805 and data['z_scale']==1 and len(data['shots'])==12
    a,b=op['frames']
    shots=[q for q in data['shots'] if q['frame'] in ('frame_000060','frame_000061')]
    for fr,shot in zip((a,b),shots,strict=True):
        assert fr['archive_sha256']==shot['sha256']
        assert hashlib.sha256((FIG/fr['file']).read_bytes()).hexdigest()==fr['png_sha256']
        assert fr['set_lens']==['objective_lens',shot['excitation']]
        assert fr['set_deflector']==['beam_deflector_upper',.5,0.]
        assert fr['pixel_size_m']==shot['pixel_m']==56e-6
        np.testing.assert_allclose(fr['centroid_xy_m'],shot['measured_xy_m'],rtol=0,atol=1e-14)
    measured,predicted=[math.dist(*[q[k] for q in shots])*1e3
                        for k in ('measured_xy_m','predicted_xy_m')]
    assert np.isclose(measured,op['centroid_shift_m']*1e3)
    rms=np.sqrt(np.mean([(math.dist(q['measured_xy_m'],q['predicted_xy_m'])/q['pixel_m'])**2
                         for q in data['shots']]))
    covered=sum(q['covered'] for q in data['parameters'].values())
    return op,measured,predicted,rms,covered


def pictures(p,y,side):
    op,meas,pred,rms,covered=spot_data()
    points=[]
    for i,fr in enumerate(op['frames']):
        x=33+i*(side+7)
        scale=side/(fr['pixels']*fr['pixel_size_m'])
        img=imread(FIG/fr['file'])
        assert img.shape[:2]==(fr['pixels'],)*2
        p.ax.imshow(img,cmap='gray',vmin=0,vmax=1,extent=[x,x+side,y+side,y],
                    interpolation='antialiased',zorder=1.5)
        p.ax.set_aspect('auto')
        p.text(x+7,y+11,f"Drive {fr['set_lens'][1]:.2f}",9.6,WHITE,True)
        p.path([(x+7,y+side-10),(x+7+.01*scale,y+side-10)],WHITE,1.8)
        p.text(x+12+.01*scale,y+side-10,"10 mm",9.2,WHITE,True)
        u,v=fr['centroid_xy_m']
        points.append((scale*u,-scale*v))
        for j,(dx,dy) in enumerate(points):
            cx,cy=x+side/2+dx,y+side/2+dy
            p.circle(cx,cy,2.1,INK,MINT if j==0 else '#FFB676',1.25)
        if i:
            a,b=points
            p.path([(x+side/2+u,y+side/2+v) for u,v in points],WHITE,.85)
    return meas,pred,rms,covered


def records(name):
    with (ROOT/'results'/name).open() as stream:
        return list(csv.DictReader(stream))


def validation(p,stats,y):
    section(p,y,"Benchmarks","ADAPTIVE PHYSICS    /    RESERVED SEEDS 865–876")
    exposure = records('exposure.csv')
    rows=[]
    for key,label in [('L1','1  ·  18 parameters'),('L2','2  ·  33 parameters'),('prior','3  ·  Prior only'),
                      ('old','3  ·  Earlier'),('L3','3  ·  52 parameters')]:
        r=stats['holdout'][key]
        worst=r['worst_seeds']
        note=str(worst[0]) if len(worst)==1 else f"{len(worst)} seeds"
        times = [float(a['exposure_s']) for a in exposure if a['level']==key]
        if times:
            assert len(times)==12
        seconds=f"{np.mean(times):.3f}" if times else ('0' if key=='prior' else '—')
        rows.append([label,f"{r['submitted']}/{r['n']}",f"{r['frames']:.1f}",seconds,f"{r['score']:.3f}",ci(r),
                     f"{r['worst']:.3f} ({note})",'—' if r['coverage'] is None else f"{r['coverage']:.1%}"])
    table(p,y+16,['Level · variant','Files','Frames','Exp. (s)','Score','95% interval','Worst (seed)','Coverage'],
          [42,159,207,255,296,380,472,552],rows,highlight=4,height=19.3,size=10.15)
    for k,line in enumerate([
        'Means over 12 seeds. Exposure sums camera integration times per seed. It excludes readout and computation.',
        'Intervals use 20,000 seed resamples. Coverage counts true parameters within two reported standard deviations.',
        'Missing files for 865, 872 and 875 scored zero. We revised the interval checks and reran L3 on the same seeds.',
        'The new L3 row measures recovery on known cases. Independent validation requires fresh columns.']):
        p.text(33,y+146+k*14,line,9.85,STEEL if k<2 else INK)


def standards(p,y,side):
    au=next(r for r in records('camera_lengths.csv') if (r['seed'],r['frame'])==('805','86'))
    grid=next(r for r in records('magnification.csv') if (r['seed'],r['frame'])==('801','112'))
    for i,(title,file,bar_px,caption) in enumerate([
            ('Au {200}', 'au86.png',3*float(au['pre_Au_px_per_inv_nm']),'3 nm⁻¹'),
            ('Cross grating','grating112.png',2000/float(grid['sample_nm_per_px']),'2 µm')]):
        x=33+(i+2)*(side+7)
        img=imread(FIG/file)
        assert img.shape[:2]==((1024,1024) if not i else (224,224))
        p.ax.imshow(img,cmap='gray',vmin=0,vmax=1,extent=[x,x+side,y+side,y],
                    interpolation='antialiased',zorder=1.5)
        p.ax.set_aspect('auto')
        if i:
            for yy in (y,y+side-19):
                p.ax.add_patch(Rectangle((x,yy),side,19,fc=NAVY,alpha=.88,zorder=2))
        else:
            # Thin rings locate measured spots. Only the pre-diffraction model sets the bar.
            r=side*float(au['radius_m'])/float(au['pixel_m'])/len(img)
            for k in range(4):
                a=float(au['azimuth_rad'])+k*math.pi/2
                p.circle(x+side/2+r*math.cos(a),y+side/2-r*math.sin(a),4.3,"none",MINT,.75)
        p.text(x+7,y+11,title,9.6,WHITE,True)
        end=x+7+side*bar_px/len(img)
        p.path([(x+7,y+side-10),(end,y+side-10)],WHITE,1.8)
        p.text(end+6,y+side-10,caption,9.5,WHITE,True)
    return au,grid


def overview(stats):
    p=Page()
    p.header("300 kV     /     CALIBRATION","Perturb · Ray-trace · Invert",
             "Estimate 52 hidden parameters of a 300 kV transmission electron microscope from its digital twin.")
    p.text(33,121,'Problem',10.8,TEAL,True)
    p.text(98,121,'Lens gain and geometry can produce similar shifts. Each estimate needs an uncertainty.',10.65)
    p.text(98,136,'Score = 0.6 × accuracy + 0.4 × interval quality. Both use the prior spread as the error scale.',10.65)
    p.text(33,154,'Approach',10.8,TEAL,True)
    p.text(98,154,'Vary excitations, ray-trace the same settings and fit the mismatch across the column.',10.65)
    scheme(p,stats)
    section(p,308,'Metrology','9 LENSES    /    5 DEFLECTORS    /    1 CONDENSER APERTURE')
    for y,key,line in [
        (330,'Current','Normalize by current ratios to cancel gain. Opposite ramps to one setting isolate hysteresis.'),
        (348,'Optics','Deflect the beam and sweep the objective. Centroid shifts constrain the lens response.'),
        (366,'Focus','Extrapolate Au spot separation to zero, then widen illumination to resolve the 463 nm grating.')]:
        p.circle(36,y,2,TEAL)
        p.text(45,y,key,10.65,TEAL,True)
        p.text(109,y,line,10.15)
    m,q,rms,cov=pictures(p,380,127)
    au,grid=standards(p,380,127)
    p.text(33,520,f'Shift   {m:.3f} mm measured   /   {q:.3f} mm predicted',10.2,TEAL,True)
    p.text(301,520,'Diffraction',10.2,TEAL,True)
    p.text(435,520,'Specimen plane',10.2,TEAL,True)
    p.text(33,535,'Seed 805  ·  56 µm per detector pixel',9.7,STEEL)
    p.text(301,535,'805  ·  Pre-Au model',9.7,STEEL)
    p.text(435,535,f"801  ·  {float(grid['magnification']):.0f}×",9.7,STEEL)
    validation(p,stats,557)
    p.text(33,767,"Intervals",10.9,TEAL,True)
    p.text(98,767,'L3 uses a 1.5× width factor set on development seeds. In three reruns, numerical checks',10.45)
    p.text(98,783,'triggered wider intervals. We kept finite estimates and set affected widths to at least prior width.',10.2)
    p.footer('Bragg & Bragg (1913) · Diffraction     /     Coleman & Li (1996) · Bounded least squares','01   /   02')
    return p


def evidence(stats):
    p=Page()
    s=methods(stats)
    p.header("LEVEL 3     /     DEVELOPMENT","Calibration and short scans",
             "A fit adjusts 52 parameters locally using recorded signals. It needs no new images or microscope calls.")
    section(p,125,"Optical calibration","SIMULATED DETECTOR    /    300 kV")
    p.text(33,147,'Diffraction',10.6,TEAL,True)
    p.text(107,147,'R ≈ Lλ/d relates spot radius R to effective camera length L. For Au {200}, d = 0.2039 nm.',10.4)
    p.text(107,162,'The 1.969 pm electron wavelength λ and a fit to 86 specimen-out frames set the diffraction bar.',10.35)
    p.text(33,180,'Imaging',10.6,TEAL,True)
    p.text(107,180,'Fit the 2,160 lines/mm cross grating. The projected pitch divided by 463 nm gives magnification.',10.2)
    diff=[a for a in records('camera_lengths.csv') if a['seed']=='805'][:3]
    grid=[a for a in records('magnification.csv') if a['seed']=='801'][:3]
    for x,label,head,rows in [
            (33,'Camera length  ·  Seed 805',['Frame','Pre-Au L','Au L','ΔL %'],
              [[a['frame'],f"{float(a['pre_Au_length_m']):.3f} m",f"{float(a['effective_length_m']):.3f} m",
                f"{float(a['delta_length_pct']):+.2f}".replace('-','−')] for a in diff]),
            (305,'Magnification  ·  Seed 801',['Frame','Cells','Scale','nm/px'],
              [[a['frame'],a['cells'],f"{float(a['magnification']):.0f}×",f"{float(a['sample_nm_per_px']):.2f}"] for a in grid])]:
        p.text(x,202,label,11.1,TEAL,True)
        for j,row in enumerate([head]+rows):
            y=213+j*17
            p.box(x,y,257,17,NAVY if j==0 else PALE if j%2 else WHITE)
            for k,(dx,v) in enumerate(zip((9,106,177,247),row)):
                p.text(x+dx,y+8.5,v,9.8 if not j else 10.1,WHITE if not j else INK,
                       not j or k==0,'left' if not k else 'right')
    p.text(33,293,'ΔL compares the measured Au length with the pre-Au prediction, as a percentage of the prediction.',9.95,STEEL)
    row=diff[2]
    assert row['frame']=='88'
    p.text(33,308,f"Frame 88  ·  Projectors at {float(row['projector_lens_1']):.2f} and {float(row['projector_lens_2']):.2f}. Updating only their axial positions from the Au fit shifts the",10.05)
    p.text(33,322,f"prediction from {float(row['pre_Au_length_m']):.3f} to {float(row['projector_z_only_length_m']):.3f} m. This sensitivity check uses the diffraction data, including frame 88.",10.05)
    p.text(33,339,'Inversion',10.4,TEAL,True)
    p.text(98,339,'χ² = Σ (r / σ)² scales residuals r by their uncertainties σ. We fit within bounds using priors.',10.25)

    section(p,362,'Neural starts at 32 frames','LEVEL 3    /    28 PAIRED DEVELOPMENT SEEDS 801–828')
    a,b=s[32,'random8'],s[32,'hybrid8']
    same=comparison(stats,32,'hybrid8','random8')
    p.text(33,382,f"Eight starts on identical frames    Physics {a['score']:.4f}    Hybrid {b['score']:.4f}    Δ {signed(same['delta'])}    95% CI {ci(same,True)}",10.3,TEAL,True)
    p.text(33,397,f"Scores below 0.70 fell from {a['below_0_7']} to {b['below_0_7']}. The worst score rose from {a['worst']:.4f} to {b['worst']:.4f}. The cutoff is descriptive.",10.1)
    keys=['random8','hybrid8','nominal','causal','network','hybrid1','hybrid4']
    entries=[[str(n)]+[f"{s[n,k]['score']:.4f}" for k in keys] for n in (32,40,64)]
    table(p,407,['Frames','Physics ×8','Hybrid ×8','Nominal','Staged','Net only','Hybrid ×1','Hybrid ×4'],
          [42,155,220,286,350,415,482,552],entries,height=17.0,highlight=0,size=10.4)
    half=comparison(stats,32,'hybrid1','causal',64)
    h,st=s[32,'hybrid1'],s[64,'causal']
    p.text(33,489,f"Hybrid ×1 at 32 frames vs staged physics at 64    Mean Δ {signed(half['delta'])}    Median {signed(half['median'])}    {half['wins']} wins, {half['losses']} losses",10.15,INK,True)
    p.text(33,504,f"Hybrid had {h['below_0_7']} score below 0.70 (worst {h['worst']:.4f}) vs {st['below_0_7']} (worst {st['worst']:.4f}). Training seed overlap is unknown.",10.25)
    p.text(33,519,'Staged physics fits upstream optics first. We did not run the adaptive solver at these reduced budgets.',10.1)
    p.text(33,538,'Starts',10.6,TEAL,True)
    p.text(99,538,'×8 reuses the same images for eight initial parameter sets. We keep the lowest penalized cost.',10.1)
    p.text(99,553,'Physics uses nominal values and seven prior draws. Hybrid uses a trained flow’s median and draws.',10.05)
    caps=stats['diagnostics']['selected_fits']
    limited,other=caps['at_cap'],caps['below_cap']
    fitted=limited['n']+other['n']
    p.text(33,570,'Evaluation',10.5,TEAL,True)
    p.text(99,570,'Each evaluation compares one trial set of ray-traced predictions with the recorded measurements.',10.05)
    p.box(33,580,529,19,PALE)
    p.text(42,589.5,'Fit limits',10.1,TEAL,True)
    for x,label in [(103,'1 start · 35 evaluations'),(238,'4 starts · 30 evaluations each'),(403,'8 starts · 28 evaluations each')]:
        p.text(x,589.5,label,10.15,INK,True)
    p.text(33,612,'Stopping',10.5,TEAL,True)
    p.text(99,612,f"We scored all {fitted} final estimates as returned. The {limited['n']} fits at the cap averaged {limited['score']:.3f} vs {other['score']:.3f} for the rest.",10.0)
    p.text(33,628,'Runtime',10.5,TEAL,True)
    p.text(99,628,'The server’s separate 90-minute time limit per seed starts with the first request.',10.15)
    section(p,655,'Transfer','TITAN GEOMETRY    /    HARDWARE VALIDATION PENDING')
    p.box(33,667,529,18,NAVY)
    p.text(43,676,'Digital twin',10,WHITE,True)
    p.text(284,676,'Proposed hardware checks',10,WHITE,True)
    for i,(l,r) in enumerate([('Exact current readback','Measure current repeatability after normalization.'),
                               ('Known pitch and centered detector','Calibrate pixel pitch, beam center and rotation.'),
                               ('Ideal specimen and shared ray model','Test defects and independent field models.')]):
        y=694+18*i
        if not i%2:p.box(33,y-9,529,18,PALE)
        p.text(43,y,l,10.15)
        p.text(284,y,r,10.15)
    transfer=stats['transfer']
    p.text(33,755,'Profile',10.65,TEAL,True)
    p.text(99,755,f"Moving projector 2 by 2 mm in both models gave {transfer['score']:.3f} at level 1 in {transfer['frames']} frames (seed 801).",10.3)
    p.text(33,772,'Limits',10.65,TEAL,True)
    p.text(99,772,'The solver assumes Titan lens roles. A different topology needs a new gun map and scan plan.',10.25)
    p.text(99,787,'Next, validate coverage on fresh columns and test stopping at a fixed accuracy target.',10.25)
    p.footer('Lipman et al. (2023) · Flow Matching for Generative Modeling     /     Full calibration tables in the code archive','02   /   02')
    return p


def score_plot(stats):
    results=methods(stats)
    fig=Figure(figsize=(8,2.7),facecolor=WHITE)
    ax=fig.add_axes([.09,.21,.65,.63])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelcolor=STEEL,pad=6)
    ax.set(ylim=(.675,.92),xlim=(30,66),xticks=[32,40,64],yticks=[.7,.75,.8,.85,.9])
    ax.set_xlabel('Camera frames',color=INK)
    ax.set_title('Mean score   /   28 paired development seeds   /   Eight starts each',loc='left',
                 color=INK,fontsize=12,weight='bold',pad=10)
    ax.grid(axis='y',color=LINE,lw=.7)
    for key,label,col,marker in [('hybrid8','Neural starts',TEAL,'o'),('random8','Physics starts',RUST,'s')]:
        ys=[results[n,key]['score'] for n in (32,40,64)]
        ax.plot([32,40,64],ys,color=col,marker=marker,lw=2.2,ms=6)
        ax.text(66,ys[-1],label,va='center',color=col,weight='bold',fontsize=11)
    fig.savefig(FIG/'score_frames.png',dpi=180)


def build():
    stats=summary()
    if stats != json.loads((ROOT/'results/summary.json').read_text()):
        raise ValueError("Recompute results with python -m tools.benchmark_summary")
    first,second=overview(stats),evidence(stats)
    score_plot(stats)
    with PdfPages(ROOT/'MIC-challenge-2-04_Report.pdf',metadata=METADATA) as pdf:
        pdf.savefig(first.fig)
        pdf.savefig(second.fig)
    second.fig.savefig(FIG/'physics_check.png',dpi=150)
    first.fig.savefig(FIG/'schematic.png',bbox_inches=mpl.transforms.Bbox.from_extents(0,(H-290)/72,W/72,(H-171)/72),dpi=220)
    first.fig.savefig(FIG/'beam_shift.png',bbox_inches=mpl.transforms.Bbox.from_extents(25/72,(H-541)/72,(W-25)/72,(H-374)/72),dpi=220)


if __name__ == '__main__':
    build()
