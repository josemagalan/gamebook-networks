"""Builds the supplementary file of the article from the results of the repository. Usage: supp.py RESULTS FIGURES OUT.docx"""
import sys,re,pandas as pd,numpy as np
from docx import Document
from docx.shared import Pt,Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
R,F,OUT=sys.argv[1:]
rd=lambda n:pd.read_csv(f'{R}/{n}.csv',dtype={'book':str})
d=Document(); s=d.sections[0]; s.page_width,s.page_height=Cm(29.7),Cm(21); s.orientation=WD_ORIENT.LANDSCAPE
for m in('left_margin','right_margin','top_margin','bottom_margin'): setattr(s,m,Cm(2))
st=d.styles['Normal']; st.font.name='Calibri'; st.font.size=Pt(10.5)
def P(t,style=None,size=None,italic=False):
    p=d.add_paragraph(style=style)
    for i,x in enumerate(re.split(r'\*(.+?)\*',t)):
        r=p.add_run(x); r.italic=italic^(i%2==1)
        if size:r.font.size=Pt(size)
    return p
def f(x,n=2,pct=False,sign=False):
    if x is None or (isinstance(x,float) and np.isnan(x)): return '—'
    if isinstance(x,str): return x
    v=f'{x*100:.0f}%' if pct else f'{x:+.{n}f}' if sign else f'{x:.{n}f}'
    return v.replace('-','−')
def pt(x): x*=100; return f(x,1 if abs(x)<.5 else 0,sign=True) if abs(x)>=.05 else '0.0'
def pv(x): return '—' if pd.isna(x) else '<0.001' if x<.001 else f'{x:.3f}'
def T(title,head,rows,note=None,size=8.5):
    p=P(title); p.paragraph_format.keep_with_next=True; p.paragraph_format.space_before=Pt(10); p.runs[0].bold=True
    t=d.add_table(1,len(head)); t.style='Light List Accent 1' if 0 else 'Table Grid'
    for c,h in zip(t.rows[0].cells,head): c.text=h; c.paragraphs[0].runs[0].bold=True
    tp=t.rows[0]._tr.get_or_add_trPr(); e=O('w:tblHeader'); tp.append(e)
    for r in rows:
        for c,x in zip(t.add_row().cells,r): c.text=str(x)
    for i,row in enumerate(t.rows):
        q=row._tr.get_or_add_trPr(); q.insert(0,O('w:cantSplit'))
        for j,c in enumerate(row.cells):
            for p in c.paragraphs:
                p.paragraph_format.space_after=Pt(0)
                if j and len(str(rows[0][j]))<26: p.alignment=AL.RIGHT
                for r in p.runs:r.font.size=Pt(size)
    if len(head)>3:
        w=[Cm(4.6)]+[Cm(21/(len(head)-1))]*(len(head)-1); t.autofit=False
        g=t._tbl.tblGrid.findall(qn('w:gridCol'))
        for k,x in zip(g,w): k.set(qn('w:w'),str(int(x/635)))
        for row in t.rows:
            for c,x in zip(row.cells,w): c.width=x
    if note: P(note,size=9)
def IM(n,cap,w):
    p=d.add_paragraph(); p.alignment=AL.CENTER; p.paragraph_format.keep_with_next=True
    pic=p.add_run().add_picture(f'{F}/{n}.png',width=Cm(w)); pic._inline.docPr.set('descr',re.sub(r'\*','',cap)); P(cap,size=9.5)
N={'decisions_per_reading':'Decisions per reading','depth_first_ending':'Depth of first ending','depth_mean':'Mean depth of endings','depth_max':'Maximum depth','depth_sd':'Spread of ending depths (SD)','ending_evenness':'Evenness of endings','likeliest_ending':'Probability of likeliest ending','compactness':'Compactness (pages)','stratum':'Stratum (pages)','compactness_decisions':'Compactness (decisions)','stratum_decisions':'Stratum (decisions)','treeness':'Treeness','partial_bottleneck':'Partial bottleneck','share_in_loops':'Nodes in loops','triad_021C':'Chains (three nodes)','triad_021D':'Forks','triad_021U':'Merges','triad_030T':'Shortcuts','triad_030C':'Three-node cycles','pages':'Pages','decisions':'Decisions','endings':'Endings','ending_share':'Endings per node','options_per_decision':'Options per decision','reconverging_options':'Reconvergence','pages_per_reading':'Pages per reading','median_jump':'Median length of a jump (pages)','pages_to_first_decision':'Pages to first decision','options_to_shared_pages':'Options to pages reached by another link','seen_in_one':'Pages seen in one random reading','readings_half':'Readings to see half the pages','readings_80':'Readings to see 80% of the pages','decision_page_share':'Pages with a decision','pages_per_choice_in_reading':'Pages per page with a choice, in a reading'}
MO={'tree':'Growing tree','late':'Late-ending tree','uniform':'Uniform tree','degree':'Degree','distance':'Distance','strict':'Strict'}
SE={'CYOA':'Choose Your Own Adventure','GA':'Globo Azul [CYOA for Younger Readers]','DD':'Endless Quest','SO':'S.O.S.','MV':'Multiaventura','TT':'La Máquina del Tiempo [Time Machine]','PE':'Escalofrío [Choose Your Own Nightmare]','RG':'El reto de las galaxias [Star Challenge]','MG':'Magos y Guerreros [Wizards, Warriors & You]','WD':'Walt Disney [CYOA: Walt Disney]','TW':'Twistaplot','TJ':'Transformers [Find Your Fate Junior]','EM':'Encuentra tu propio misterio [Plot-Your-Own Horror Stories]','IJ':'Indiana Jones [Find Your Fate]','PP':'Pick-a-Path'}
d.add_heading('Supplementary material: The network structure of first-generation gamebooks',0)
P('All tables are generated from the results of the code that accompanies the article. CYOA stands for *Choose Your Own Adventure*. Section numbers refer to the article.')
d.add_heading('S1. Methods for groups and identification of series',1)
P('*Measures.* Table S1 lists the 27 measures used in Section 5.5. The groups use the 18 of size and shape. The identification of series adds the nine that describe types of ending, which exist only for the books we transcribed. A book is included if at least 80% of its endings are coded, and at least 60% without counting those added in later corrections.')
P('*Groups.* Measures were clipped to their 1st and 99th percentiles, standardised, reduced to the principal components that keep 90% of the variance and clustered with k-means (ten starts). We compared the partition with Ward’s method and a Gaussian mixture through the adjusted Rand index (Hubert and Arabie 1985), its separation with the silhouette (Rousseeuw 1987) of simulated clouds that have the same distributions and rank correlations but no groups, its stability with subsamples of 80% of the books, and its match with the collections through adjusted mutual information (Vinh, Epps, and Bailey 2010).')
P('*Identification of series.* Each class is an original series. The main corpus, the other editions and the other titles of CYOA form one class, and a translated collection joins its original. Only series with at least eight books are included. Missing values are filled with the median and each measure is clipped to its 1st and 99th percentiles, both taken from the training books alone. Balanced accuracy is the mean over series of the share of books correctly assigned. Its 95% intervals come from resampling the books of each series 1,000 times; they do not include the variation between partitions, which is reported separately where the partition was repeated. The random forest of Table S9 has fixed parameters (400 trees; five folds repeated 20 times). In the row *no author in both training and test sets*, all the books of an author fall in the same fold. It covers the series with books by at least three authors. The ten families of Tables S10a to S10c choose their parameters with three inner folds within each training set (five folds repeated five times). They include random forests (Breiman 2001), extremely randomised trees (Geurts, Ernst, and Wehenkel 2006) and gradient boosting with LightGBM (Ke et al. 2017).')
P('*Shapley values.* These divide the accuracy above chance among sets of measures (Shapley 1953; see Lundberg and Lee 2017 for their use with predictive models). We computed them exactly, by training each model with every combination of sets and scoring it on books left out of training. These models have fixed parameters (300 trees, or a discriminant with shrinkage 0.2), so their accuracy is not that of Table S10a.')
L=[('Pages, decisions, endings','Size','log(1 + x)'),('Options per decision','Shape','—'),('Endings per node of the decision network','Shape','—'),('Reconvergence','Shape','square root'),('Share of nodes in loops','Shape','square root'),('Depth of first ending; mean depth of endings; maximum depth of any node','Shape','log(1 + x)'),('Decisions per reading','Shape','log(1 + x), with x capped at 60'),('Probability of likeliest ending','Shape','—'),('Compactness and stratum of the decision network','Shape','—'),('Treeness','Shape','—'),('Partial bottleneck','Shape','—'),('Pages per node of the decision network','Shape','log'),('Pages to first decision','Shape','log(1 + x)'),('Share of endings of each type: death, trapped, failure, return, success, new life, open','Types of ending','—'),('Share of bad endings; share of good endings','Types of ending','—')]
T('Table S1. Measures used in Section 5.5.',['Measure','Set','Transformation'],L)
d.add_heading('S2. Null models',1)
P('*Swapping models.* For each book, each of the three models runs one chain of attempted swaps, with O the number of links that leave pages with more than one exit. The first 40 × O attempts are discarded, and one replicate is then kept every 4 × O attempts. A swap that breaks a constraint is rejected and counts as an attempt. In the distance and strict models, the two links chosen for each attempt share the same direction and length class.')
z=rd('null_models_A'); obs=z.drop_duplicates('measure').set_index('measure').observed; z=z.set_index(['measure','model'])
rows=[]
for m in obs.index:
    k=2 if obs[m]>2 or m=='depth_sd' else 3; r=[N[m],f(obs[m],k)]
    for q in MO:
        if (m,q) not in z.index or pd.isna(z.p[m,q]): r.append('—')
        else: r.append(f"{f(z.expected[m,q],k)} (p {pv(z.p[m,q])}, q {pv(z.q[m,q])})")
    rows.append(r)
T('Table S2. Means of the 90 books and expected values under the six null models.',['Measure','Observed']+list(MO.values()),rows,'q values correct for the false discovery rate within each model. A dash marks measures that are fixed by the model or do not apply. With 500 replicates the smallest p is 0.002.',7.5)
z=rd('null_models_subsets'); rows=[]
for (b,n),g in z.groupby(['books','n'],sort=False):
    g=g.set_index(['model','measure'])
    def c(q,m,k=2): x=g.loc[(q,m)]; return f'{f(x.expected,k)} ({pv(x.p)})'
    o=g.loc['tree'].observed; dr='decisions_per_reading'
    rows.append([b.capitalize() if b[0].islower() else b.replace('-','–'),n,f(o.decisions_per_reading)]+[c(q,dr) for q in ('tree','late','distance','strict')]+[int(g.books_above['late',dr]),f(o.depth_sd),c('tree','depth_sd'),c('late','depth_sd'),f(o.ending_evenness,3),c('tree','ending_evenness',3),c('late','ending_evenness',3)])
T('Table S3. The books against random networks, by type of book, period and author.',['Books','n','Decisions per reading','Growing tree (p)','Late-ending tree (p)','Distance (p)','Strict (p)','Books above late-ending mean','Spread of depths (SD)','Growing tree (p)','Late-ending tree (p)','Evenness','Growing tree (p)','Late-ending tree (p)'],rows,'p-values are not corrected. Authors with four or more books. The random trees keep the decisions of each book but cannot join paths, so for the books with reconvergence they have more endings than the book (3.9 on average).',7)
d.add_heading('S3. Year and author',1)
z=rd('trend_shape'); SH={'line':'Straight line','step':'Step','decline then level':'Decline, then plateau','line and step':'Straight line with a step'}
T('Table S4a. Shape of the fall in decisions (logarithm) with the year of the original.',['Books','n','Shape','AIC','Year of change (95% interval)','Change per year'],[[{'main':'The 90 books','other titles':'Other titles of the series, 1979–98','all':'Both'}[r.books],r.n,SH[r['shape']],f(r.aic,1),'—' if pd.isna(r.year) else f'{r.year:.0f}'+('' if pd.isna(r.year_low) else f' ({r.year_low:.0f} to {r.year_high:.0f})'),'—' if pd.isna(r.change_per_year) else f(r.change_per_year*100,1)+'%'] for _,r in z.iterrows()],'Lower AIC is better. The year of change is searched between 1980 and 1995. In the straight line with a step, the step is upwards.')
z=rd('trend_within_author'); rows=[]
for (b,a),g in z.groupby(['books','author'],sort=False):
    g=g.set_index('measure'); rows.append([{'main':'The 90 books','all':'The 90 books and the other titles, to 1998'}[b],a.capitalize() if a.startswith('all') else a,g.n.iloc[0]]+[f'{f(g.rho[m])} ({pv(g.p[m])})' for m in g.index])
T('Table S4b. Correlation with year inside each author (Spearman’s rho, p in parentheses).',['Books','Author','n']+[N[m] for m in g.index],rows,'All authors: authors with two or more books; ranks after subtracting each author’s mean, with years permuted within author.')
z=rd('author_effect').set_index('measure'); y=rd('year_author').set_index('measure'); k=rd('packard_montgomery').set_index('measure')
T('Table S4c. Effect of year and author, and the two most prolific authors.',['Measure','rho with year (q)','Author, partial R²','Adjusted','F(6, 62)','q','With curved year','Median, Packard (28)','Median, Montgomery (15)','Delta','q'],[[N[m],f'{f(y.rho_year[m])} ({pv(y.q_year[m])})',f(z.partial_r2[m]),f(z.adjusted[m]),f(z.F[m],1),pv(y.q_author[m]),f(z.partial_r2_curved_year[m]),f(k.median_packard[m],2),f(k.median_montgomery[m],2),f(k.delta[m]),pv(k.q[m])] for m in z.index],'Year: the 90 books. Author: the seven authors with four or more books (70 books), on ranks after year. The q values for year and author are adjusted separately within the first 15 measures and the last seven; those for Packard against Montgomery, across all 22.',8)
d.add_heading('S4. Comparison with other collections',1)
z=rd('missing_endings'); T('Table S5a. Cliff’s delta for endings if every comparison network lacked the same share of its true endings.',['True endings missing','Delta','95% interval'],[[f'{r.missing*100:.0f}%',f(r.delta),f'{f(r.ci_low)} to {f(r.ci_high)}'] for r in z.itertuples()],'If a share *r* is missing, the true number is the observed count divided by 1 − *r*.')
z=rd('collections_against_main'); T('Table S5b. Comparison collections with at least four works, by their median.',['Measure','Main corpus','Collections','Below the main corpus','Above'],[[N[r.measure],f(r.main,3 if r.main<1 else 0),r.collections,r.below_main,r.above_main] for r in z.itertuples()],'For decisions and for reconvergence, one collection has the same median as the main corpus.')
z=rd('collections_subsets'); rows=[]
for c,g in z.groupby('comparison',sort=False):
    g=g.set_index('measure'); rows.append([re.sub('read by us','transcribed by us',re.sub(r'(\d{4})-(\d{4})',r'\1–\2',c.capitalize())).replace('ee02 and ee03','two of the three books that share a structure'),g.works.iloc[0]]+[f(g.delta[m])+('' if pd.isna(g.ci_low[m]) else f' ({f(g.ci_low[m])} to {f(g.ci_high[m])})') for m in('pages','decisions','endings','reconverging_options')])
T('Table S5c. Cliff’s delta of the main corpus against different sets of works.',['Compared with','Works','Pages','Decisions','Endings','Reconvergence'],rows,'Sister series are the related series from the same publisher as the original. Three comparison works, *La Mariposa de Oro*, *El Nieto de Frankenstein* and *El Rally de los Faraones*, share their structure from page 35 on; the row without two of them keeps only the first.')
z=rd('reading_effort_summary').set_index('measure'); H=['Measure','Median, 90 books','Median, others','Delta','rho with year (90 books)']
row=lambda m:[N[m],f(z.median_main[m],3 if z.median_main[m]<1 else 1),f(z.median_others[m],3 if z.median_others[m]<1 else 1),f(z.delta[m]),f(z.rho_year[m])]
R2=['reconverging_options','options_to_shared_pages']
T('Table S6. Two ways to measure reconvergence.',H,[row(m) for m in R2],'Reconvergence counts all the links that a book has beyond those a tree needs, per option; the direct count is the share of options whose page is reached by another link. Across the 90 books the two measures have a Spearman correlation of 0.86. The largest differences in the main corpus are in *Who Killed Harlowe Thrombey?* (0.52 and 0.32) and *You Are a Shark* (0.30 and 0.18).')
T('Table S7. Frequency of decisions and random readings needed to see the book.',H,[row(m) for m in z.index if m not in R2],'Pages per page with a choice: expected page visits divided by expected visits to pages with more than one exit, both in the page network. It is defined for 609 of the 622 comparison works. The rest have no choices or can trap a random reader in a loop without exit. Seeing half the pages takes 5,000 readings or more in four comparison works, and seeing 80% in 14; they count as higher than all the others.')
d.add_heading('S5. Structural groups',1)
z=rd('groups_medians').set_index('group').loc[['Large tree','Small tree','Reconverging','Looping']]
T('Table S8a. The four k-means groups (medians).',['']+['Large, tree-like','Small, tree-like','Reconverging','Looping'],[[N.get(c,'Works')]+[f(float(z[c][g]),0 if c in('works','pages','decisions','endings') else 2) for g in z.index] for c in z.columns])
z=rd('groups_quality'); T('Table S8b. Quality of the partition by number of groups.',['Groups','Silhouette','Silhouette without groups','Stability','Agreement with Ward','Agreement with Gaussian mixture','Match with collections (AMI)'],[[int(r.k)]+[f(x) for x in(r.silhouette,r.silhouette_without_groups,r.stability,r.agreement_ward,r.agreement_mixture,r.agreement_collections)] for r in z.itertuples()])
z=rd('loops_as_endings'); g=z[z.collection=='TT']
P(f'*Loops and the coding of failures.* Of the {len(z)} works with more than 30% of their nodes in loops, {len(g)} belong to *La Máquina del Tiempo*. Many of these loops are failures: a page that sends the reader back and offers nothing else. If pages whose only exit leads to a lower-numbered page are coded as endings and the decision network is built again, only {(z.failures_as_endings>.3).sum()} works stay above 30% and {(z.failures_as_endings==0).sum()} have no loops at all. Figure S1 shows how each series divides among the groups.')
IM('figS1_groups_by_series','*Figure S1.* Share of each series in each structural group, for series with at least eight works. Brackets give the original series of those read in translation; an asterisk marks series whose networks all come from the Transverse Reading Gallery.',12)
d.add_heading('S6. Identification of series',1)
P('Table S9 and Figure S2 use a random forest with fixed parameters, Tables S10a to S10c compare ten families of models, and Table S11 and Figure S3 divide the accuracy among sets of measures.')
z=rd('recognition'); PR={'series':'Series','largest series':'Largest series (15 books or more)','series, structure only':'Series, with gallery networks','series with several authors':'Series with three or more authors','series with several authors, authors apart':'Series with three or more authors, no author in both training and test sets','collections':'Collections instead of series'}
T('Table S9. Random forest with fixed parameters.',['Problem','Books','Classes','Chance','Measures used','Balanced accuracy','95% interval','SD between partitions'],[[PR[r.problem],r.books,r.classes,f(1/r.classes,pct=True),r.features.capitalize(),(f(r.balanced_accuracy*100,0,sign=True)+(' point' if abs(round(r.balanced_accuracy*100))==1 else ' points') if r.features.startswith('gain') else f(r.balanced_accuracy,pct=True)),f'{f(r.ci_low*100,0)} to {f(r.ci_high*100,0)}','—' if pd.isna(r.sd_between_partitions) else f(r.sd_between_partitions*100,1)] for r in z.itertuples()],size=8)
def models(n,title,sets):
    z=rd(n); g=rd(n.replace('models_','models_gains_')); o=z[z.features==sets[-1]].sort_values('balanced_accuracy',ascending=False).model
    z=z.set_index(['model','features']); g=g.set_index(['model','gain_from']); G=[x for x in('shape','types of ending') if x in g.index.get_level_values(1)]
    T(title,['Model']+[x.capitalize() for x in sets]+[f'Gain from {x} (points)' for x in G],[[m]+[f'{f(z.balanced_accuracy[m,x],pct=True)} ({f(z.ci_low[m,x]*100,0)} to {f(z.ci_high[m,x]*100,0)})' for x in sets]+[f'{pt(g.difference[m,x])} ({pt(g.ci_low[m,x])} to {pt(g.ci_high[m,x])})' for x in G] for m in o],size=8)
W=['size','size and shape','size, shape and types of ending']
a=rd('models_with_endings').iloc[0]; b=rd('models_structure_only').iloc[0]
models('models_with_endings',f'Table S10a. Ten families of models, {a.series} series and {a.books} books.',W+['year, size, shape and types of ending'])
models('models_structure_only',f'Table S10b. Ten families of models, structure only, with the gallery networks: {b.series} series and {b.books} books.',W[:2])
C=CH='choice_only/' if __import__('os').path.isdir(f'{R}/choice_only') else ''
if C:
    a=rd(C+'models_with_endings').iloc[0]; z=rd(C+'models_with_endings')
    models(C+'models_with_endings',f'Table S10c. As Table S10a, without the 16 works with additional game mechanics: {a.series} series and {a.books} books.',W)
z=rd('shapley'); GA={'forest':'Random forest','extra trees':'Extremely randomised trees','discriminant':'Linear discriminant','forest with year':'Random forest, with year','forest, structure only':'Random forest, structure only'}
G=[g for g in GA if g in set(z.game)]; pl=['pages','decisions and endings','shape','types of ending','year']; z=z.set_index(['game','players'])
T('Table S11. Shapley values: points of balanced accuracy above chance contributed by each set of measures (95% interval).',['Set of measures']+[GA[g] for g in G],[[p.capitalize()]+[f'{z.shapley[g,p]*100:.1f} ({z.ci_low[g,p]*100:.1f} to {z.ci_high[g,p]*100:.1f})' if (g,p) in z.index else 'not used' for g in G] for p in pl])
IM('figS2_recognition','*Figure S2.* Identification of series by the random forest with fixed parameters. (a) Balanced accuracy by measures used, with 95% intervals. (b) Books correctly assigned in each series.',15.5)
IM('figS3_shapley_by_series','*Figure S3.* Points of accuracy contributed by each set of measures in each series (Shapley values, random forest). For series of eight or nine books the values are only indicative.',9)
d.add_heading('References',1)
for r in ["Breiman, L. (2001) ‘Random forests’, *Machine Learning*, 45/1: 5–32. https://doi.org/10.1023/A:1010933404324","Geurts, P., Ernst, D., and Wehenkel, L. (2006) ‘Extremely randomized trees’, *Machine Learning*, 63/1: 3–42. https://doi.org/10.1007/s10994-006-6226-1","Hubert, L. and Arabie, P. (1985) ‘Comparing partitions’, *Journal of Classification*, 2/1: 193–218. https://doi.org/10.1007/BF01908075","Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017) ‘LightGBM: A highly efficient gradient boosting decision tree’, *Advances in Neural Information Processing Systems*, 30.","Lundberg, S. M. and Lee, S.-I. (2017) ‘A unified approach to interpreting model predictions’, *Advances in Neural Information Processing Systems*, 30.","Rousseeuw, P. J. (1987) ‘Silhouettes: A graphical aid to the interpretation and validation of cluster analysis’, *Journal of Computational and Applied Mathematics*, 20: 53–65. https://doi.org/10.1016/0377-0427(87)90125-7","Shapley, L. S. (1953) ‘A value for n-person games’, in H. W. Kuhn and A. W. Tucker (eds) *Contributions to the Theory of Games II*, pp. 307–18. Princeton: Princeton University Press. https://doi.org/10.1515/9781400881970-018","Vinh, N. X., Epps, J., and Bailey, J. (2010) ‘Information theoretic measures for clusterings comparison: Variants, properties, normalization and correction for chance’, *Journal of Machine Learning Research*, 11: 2837–54."]: P(r)
for z in d.settings.element.findall(qn('w:zoom')): z.set(qn('w:percent'),'100')
d.save(OUT)
