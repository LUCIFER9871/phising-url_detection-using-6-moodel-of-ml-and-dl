from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import os

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, 'PhishGuard_AI_Research_Paper_Shantanu_Kumar_Sharma.docx')

def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    el = OxmlElement('w:shd')
    el.set(qn('w:fill'), color)
    tcPr.append(el)

def borders(table):
    e = OxmlElement('w:tblBorders')
    for edge in ('top','left','bottom','right','insideH','insideV'):
        x = OxmlElement('w:' + edge)
        x.set(qn('w:val'),'single'); x.set(qn('w:sz'),'4'); x.set(qn('w:color'),'D9D9D9')
        e.append(x)
    table._tbl.tblPr.append(e)

def margins(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement('w:tcMar')
    for side in ('top','start','bottom','end'):
        x = OxmlElement('w:' + side)
        x.set(qn('w:w'),'110'); x.set(qn('w:type'),'dxa'); mar.append(x)
    tcPr.append(mar)

def repeat(row):
    trPr = row._tr.get_or_add_trPr(); x = OxmlElement('w:tblHeader'); x.set(qn('w:val'),'true'); trPr.append(x)

doc = Document()
sec = doc.sections[0]
sec.top_margin, sec.bottom_margin = Inches(.78), Inches(.72)
sec.left_margin, sec.right_margin = Inches(.82), Inches(.82)
styles = doc.styles
for n, size in [('Normal', 11), ('Title', 17), ('Heading 1', 13), ('Heading 2', 11)]:
    s = styles[n]; s.font.name = 'Times New Roman'; s._element.rPr.rFonts.set(qn('w:ascii'),'Times New Roman'); s._element.rPr.rFonts.set(qn('w:hAnsi'),'Times New Roman'); s.font.size = Pt(size); s.font.color.rgb = RGBColor(0,0,0)
for n in ('Heading 1','Heading 2'): styles[n].font.bold = True
doc.core_properties.author = 'Shantanu Kumar Sharma'
doc.core_properties.title = 'PhishGuard AI Phishing URL Detection Benchmark'

foot = sec.footer.paragraphs[0]; foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = foot.add_run('PhishGuard AI | Shantanu Kumar Sharma'); r.font.name='Times New Roman'; r.font.size=Pt(9)

def heading(text, level=1):
    p = doc.add_paragraph(style=f'Heading {level}'); p.paragraph_format.space_before=Pt(12 if level==1 else 7); p.paragraph_format.space_after=Pt(5); p.add_run(text); return p
def para(text):
    p=doc.add_paragraph(); p.paragraph_format.line_spacing=1.14; p.paragraph_format.space_after=Pt(7); p.add_run(text); return p
def bullet(text):
    p=doc.add_paragraph(style='List Bullet'); p.paragraph_format.space_after=Pt(3); p.add_run(text); return p
def figure(path, caption, width=6.2):
    if os.path.exists(path):
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(5); p.add_run().add_picture(path,width=Inches(width))
        c=doc.add_paragraph(); c.alignment=WD_ALIGN_PARAGRAPH.CENTER; c.paragraph_format.space_after=Pt(8); rr=c.add_run(caption); rr.italic=True

title=doc.add_paragraph(style='Title'); title.alignment=WD_ALIGN_PARAGRAPH.CENTER
title.add_run('PhishGuard AI Machine Learning and Deep Learning Benchmark for Phishing URL Detection')
author=doc.add_paragraph(); author.alignment=WD_ALIGN_PARAGRAPH.CENTER; author.paragraph_format.space_after=Pt(12)
rr=author.add_run('Shantanu Kumar Sharma'); rr.bold=True; rr.font.size=Pt(12)

heading('Abstract')
para('Phishing URLs remain a practical entry point for credential theft, financial fraud, and malware delivery. This paper documents PhishGuard AI, a reproducible phishing URL classification project that benchmarks three tree based machine learning models and three neural models on the PhiUSIIL Phishing URL Dataset. The implementation uses 235,795 labeled URL and webpage records, removes identifier fields, standardizes numeric predictors using training data only, and creates stratified 70 percent training, 10 percent validation, and 20 percent test partitions. XGBoost, Random Forest, LightGBM, a one dimensional convolutional neural network, a bidirectional LSTM, and a transformer are evaluated on the same held-out partition. Tree ensembles reach rounded test metrics of 1.0000, while the neural models reach F1 scores from 0.9994 to 1.0000. PhishGuard AI also provides SHAP based explanations and a Streamlit interface for interactive comparison. These results demonstrate strong within-dataset separability, but they should not be interpreted as proof of real-world robustness because the benchmark includes webpage-derived features and the study does not include temporal, adversarial, or cross-dataset testing.')
p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(8); k=p.add_run('Keywords: '); k.bold=True; p.add_run('phishing URL detection, cybersecurity, machine learning, deep learning, XGBoost, LightGBM, explainable AI, Streamlit')

heading('1 Introduction')
para('Phishing attacks use deceptive websites and URLs to persuade users to disclose credentials, payment information, or other sensitive data. Automatic URL classification can support analysts and users by prioritizing suspicious links before a visit or transaction occurs. However, a useful evaluation must distinguish high benchmark accuracy from deployment readiness. Models can perform extremely well on a fixed dataset yet degrade when attackers change infrastructure, lexical patterns, webpage templates, or hosting practices.')
para('PhishGuard AI was developed as a comparative benchmark and interactive application. The project trains six models on structured predictors extracted from URLs and associated webpages, visualizes exploratory analysis, generates evaluation plots, and computes SHAP feature attribution. This paper reports the project as implemented. It also identifies the scope boundaries needed for a responsible interpretation of its results.')

heading('2 Dataset and Preprocessing')
para('The project uses the PhiUSIIL Phishing URL Dataset from the UCI Machine Learning Repository. The local dataset contains 235,795 records: 134,850 records encoded with label 1 and 100,945 encoded with label 0. UCI describes the collection as 134,850 legitimate and 100,945 phishing URLs, with URL and webpage-source features [1]. The project retains numeric content and lexical variables while dropping FILENAME, URL, Domain, TLD, and Title. This produces 49 numeric predictors for model training.')
para('The preprocessing script uses a fixed random seed of 42 and stratified sampling to form 70 percent training, 10 percent validation, and 20 percent test partitions. The test split contains 47,159 observations. A StandardScaler is fitted only on the training partition and then applied to validation and test data, preventing the fitted scaling statistics from using held-out observations. The same persisted splits and scaler are reused across all six models.')
heading('2.1 Feature Families', 2)
bullet('URL lexical and structural signals, including URL length, character patterns, subdomain counts, obfuscation indicators, HTTPS status, and special-character ratios.')
bullet('Page and resource signals, including title and favicon indicators, redirects, iframe and popup counts, forms, hidden fields, password fields, image counts, CSS, JavaScript, and reference counts.')
bullet('Derived similarity and probability measures supplied by the dataset, including URLSimilarityIndex, TLDLegitimateProb, URLCharProb, DomainTitleMatchScore, and URLTitleMatchScore.')

heading('2.2 Relation to Earlier Work', 2)
para('The PhiUSIIL collection was introduced as part of a phishing-detection framework that combines a URL similarity index, incremental learning, and different security profiles [2]. Its feature design is broader than a URL-string-only benchmark because it incorporates both lexical observations and information collected from webpage content. That breadth is useful for studying a rich tabular classification problem, but it changes the operational assumptions of any model trained on it. A pre-click system may not have access to all page-derived signals, while a post-fetch system must retrieve content safely and quickly enough to remain useful.')
para('PhishGuard AI does not propose a new phishing feature family. Its contribution is an implementation-focused comparison of conventional ensemble methods and neural networks on the same preprocessing pipeline, together with stored models, evaluation artifacts, SHAP plots, and an interactive interface. This makes the project suitable for comparing accuracy, training cost, and interpretability under a controlled benchmark protocol.')

heading('3 Models and Experimental Design')
para('The classical model family consists of XGBoost, Random Forest, and LightGBM. XGBoost and LightGBM each use 500 estimators, while the random forest uses 300 trees. The deep learning family contains a one dimensional CNN, a BiLSTM, and a transformer. Early stopping, learning-rate reduction, dropout, and a validation partition are used during neural training. The project measures accuracy, precision, recall, F1, ROC AUC, precision-recall AUC, and Matthews correlation coefficient at a threshold of 0.5.')
para('For explainability, tree models are analyzed with SHAP TreeExplainer on a random test sample of 2,000 records. The neural models use SHAP KernelExplainer on 200 records with a small background sample. This supports feature-level inspection, but it should not be taken as a causal explanation of phishing behavior.')

heading('3.1 Classical Learning Models', 2)
para('XGBoost and LightGBM are gradient-boosted decision-tree approaches that can represent nonlinear interactions among heterogeneous tabular variables. Random Forest aggregates many independently grown decision trees and supplies a robust nonparametric baseline. These models are well suited to the project data because most retained predictors are numeric, bounded, count-based, or binary. The project trains each model with the same training and validation partitions, avoiding a comparison in which one model receives more information than another.')
para('The configuration uses moderate learning rates, subsampling, feature subsampling, and fixed random seeds for the boosting models. The random forest uses 300 trees with depth and leaf-size constraints. These settings are not claimed to be globally optimal; rather, they provide a documented experiment that can be re-run and improved through nested cross-validation or a held-out model-development study.')

heading('3.2 Neural Network Models', 2)
para('The one dimensional CNN reshapes the tabular feature vector into a short ordered sequence, applies two convolutional blocks, and uses global max pooling before a dense sigmoid classifier. The BiLSTM treats the feature vector as an ordered sequence and uses two bidirectional recurrent layers. The transformer projects the feature vector into a single token representation and applies multi-head self-attention followed by a feed-forward block. All three neural models use a binary cross-entropy objective, Adam optimization, dropout, early stopping, and learning-rate reduction on the validation loss.')
para('These neural architectures offer architectural variety, but their use with engineered tabular inputs should be interpreted carefully. The feature order is not a natural temporal sequence, so convolutional, recurrent, and attention mechanisms may have less semantic justification than they would for raw text, network traffic, or time series. Their inclusion is valuable as a benchmark comparison, not as evidence that deep learning is inherently preferable for this feature representation.')

heading('3.3 Evaluation Measures', 2)
para('Accuracy measures the proportion of correct predictions, while precision estimates the reliability of positive predictions and recall measures the proportion of positive examples recovered. The F1 score balances precision and recall. ROC AUC summarizes ranking performance across thresholds, whereas precision-recall AUC is particularly useful when the positive class is comparatively rare. Matthews correlation coefficient provides a balanced summary based on all four confusion-matrix cells. Because operational phishing detection has asymmetric costs, a future version should supplement these measures with calibration error, threshold-specific false-positive rates, detection latency, and cost-sensitive utility.')

heading('4 Results')
para('Table 1 reports the held-out test results saved by the project. All values are rounded to four decimal places in the evaluation artifacts. LightGBM was the fastest tree model, completing training in 11.7 seconds. The transformer was the fastest deep model at 207.5 seconds, whereas the BiLSTM required 3,178.1 seconds. On this benchmark, the tree ensembles are the most efficient choice because they match the rounded top test metrics with substantially lower training cost.')
table=doc.add_table(rows=1, cols=5); table.alignment=WD_TABLE_ALIGNMENT.CENTER; table.autofit=False; borders(table)
cols=[1.45,1.0,1.0,1.0,1.35]
for i,t in enumerate(['Model','Accuracy','F1','MCC','Training time']):
    cell=table.rows[0].cells[i]; cell.width=Inches(cols[i]); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER; margins(cell); shade(cell,'1F4E78'); pp=cell.paragraphs[0]; pp.alignment=WD_ALIGN_PARAGRAPH.CENTER; x=pp.add_run(t); x.bold=True; x.font.color.rgb=RGBColor(255,255,255)
repeat(table.rows[0])
data=[('XGBoost','1.0000','1.0000','1.0000','15.0 s'),('Random Forest','1.0000','1.0000','1.0000','21.3 s'),('LightGBM','1.0000','1.0000','1.0000','11.7 s'),('1D CNN','0.9993','0.9994','0.9986','349.7 s'),('BiLSTM','0.9999','0.9999','0.9997','3,178.1 s'),('Transformer','1.0000','1.0000','0.9999','207.5 s')]
for j,row in enumerate(data):
    cells=table.add_row().cells
    for i,val in enumerate(row):
        cells[i].width=Inches(cols[i]); cells[i].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER; margins(cells[i]);
        if j%2: shade(cells[i],'EAF2F8')
        pp=cells[i].paragraphs[0]; pp.alignment=WD_ALIGN_PARAGRAPH.CENTER if i>0 else WD_ALIGN_PARAGRAPH.LEFT; pp.add_run(val)
cap=doc.add_paragraph(); cap.alignment=WD_ALIGN_PARAGRAPH.CENTER; cap.paragraph_format.space_before=Pt(4); cap.paragraph_format.space_after=Pt(8); rr=cap.add_run('Table 1. Held-out test metrics and recorded training times.'); rr.italic=True
figure(os.path.join(BASE,'results','eval_model_comparison.png'),'Figure 1. Comparative performance plot generated by the project evaluation script.',6.2)
para('The near-perfect scores are informative but require careful interpretation. PhiUSIIL combines URL information with webpage-content signals and derived features. A random stratified split of one dataset can preserve strongly correlated site, template, or collection artifacts across partitions. Therefore, the present results substantiate performance on the project test split, not resistance to newly emerging, adversarial, or operationally distinct phishing campaigns.')

heading('4.1 Efficiency Comparison', 2)
para('The recorded training times make the model comparison more actionable. LightGBM reaches the rounded top metrics in 11.7 seconds, faster than XGBoost at 15.0 seconds and Random Forest at 21.3 seconds. Among the neural models, the transformer requires 207.5 seconds, the one dimensional CNN requires 349.7 seconds, and the BiLSTM requires 3,178.1 seconds. Given these measurements, LightGBM is the preferred default for a tabular benchmark deployment where training efficiency matters. The neural alternatives may still be useful for future versions trained directly on raw URLs, HTML token streams, screenshots, or temporal browsing sequences.')

heading('4.2 Interpretation of Perfect Scores', 2)
para('Three models report 1.0000 for each saved metric after rounding, and the transformer reports 1.0000 for accuracy, recall, F1, ROC AUC, and PR AUC. Such values can occur when the test distribution is highly separable, but they are also a reason to investigate hidden sources of optimism. Recommended checks include duplicate detection before splitting, grouping by registrable domain or webpage template, feature-availability auditing, chronological holdout, and cross-dataset evaluation. The paper therefore reports the metrics faithfully while avoiding an unsupported claim that every unseen URL can be classified perfectly.')

heading('5 Explainability and Application Design')
para('The project produces SHAP beeswarm and ranked bar plots for every model. These artifacts make it possible to inspect which feature values contributed most to a prediction in the benchmark setting. The Streamlit application loads saved models and the common scaler, displays a multi-model inference table, shows benchmark plots and SHAP graphics, and provides a curated-sample workflow alongside a lightweight custom URL demonstration.')
figure(os.path.join(BASE,'results','shap_LightGBM_bar.png'),'Figure 2. LightGBM top feature importance plot generated by SHAP.',5.7)
para('The custom URL path in the application is a demonstration feature, not a full production extractor. It changes a few lexical values inside a baseline feature vector rather than collecting all webpage and derived features used in training. A production deployment would need a validated feature extraction service, safe webpage retrieval controls, input normalization, monitoring, and a clear policy for uncertainty and false positives.')

heading('5.1 System Workflow', 2)
para('The project workflow begins with dataset ingestion and exploratory analysis. The preprocessing script removes selected identifiers, builds stratified partitions, fits the training-only scaler, and saves arrays and metadata to a compressed file. Independent training scripts then fit the classical and neural models. A unified evaluation script reloads each stored model, scores the common test partition, writes a metrics table, and creates ROC, precision-recall, confusion-matrix, and model-comparison graphics. Finally, the explainability script computes SHAP artifacts and the Streamlit application presents the stored outputs and live model inference.')
para('This separation of preparation, training, evaluation, explainability, and presentation is a practical strength. It reduces the risk that the application silently recomputes preprocessing differently from the benchmark code. It also makes it straightforward to replace individual components, such as the feature extractor or one model family, without rewriting the entire system.')

heading('5.2 Security Considerations for Deployment', 2)
para('A deployed phishing detector should not simply fetch every submitted URL with unrestricted access. Safe retrieval requires isolation, request timeouts, redirect limits, DNS and private-address controls, content-size limits, and logging that avoids storing unnecessary sensitive content. The system should also separate a pre-click lexical score from an optional post-fetch content score, because the latter can create privacy, safety, latency, and availability challenges. Human-readable explanations should identify the model signal without revealing a detailed detection-evasion recipe to attackers.')

heading('6 Limitations and Threats to Validity')
para('Several limitations should accompany any use of PhishGuard AI results. First, the benchmark does not include cross-dataset, time-based, or adversarial robustness evaluation. Second, webpage-derived features may be unavailable, delayed, or unsafe to collect in a real-time setting. Third, perfect rounded test values should trigger a leakage audit, duplicate and domain-overlap analysis, and external validation rather than a claim of universal accuracy. Fourth, the UCI documentation assigns the larger class to legitimate URLs, while the current interface presents label 1 as phishing for its curated samples. Class semantics must be reconciled and verified end-to-end before the application is used to communicate a user-facing verdict.')
para('The project should be treated as a research and demonstration system. It is not a replacement for browser protections, security operations review, or user education. Future evaluation should hold out domains and collection periods, test obfuscation and homograph variants, measure calibration, report false-positive costs, and validate against independently collected phishing feeds and benign traffic.')

heading('6.1 Reproducibility and Data Governance', 2)
para('The saved scaler, model files, compressed data partitions, metrics files, and generated figures give PhishGuard AI a reproducible structure. Reproducibility should still include an environment specification, package versions, hardware details, exact dataset checksum, and a documented data-acquisition date. Dataset license terms and data provenance should be retained in the project documentation. If the system is extended with live URLs or user-submitted examples, those records should be handled as potentially sensitive security data and governed by clear retention and access controls.')

heading('6.2 Future Research Plan', 2)
para('The next evaluation should create a domain-grouped split in which related domains cannot appear in both training and testing, followed by a chronological split that tests concept drift. It should then measure performance on an external phishing feed paired with independently sourced benign URLs. Robustness tests should include typosquatting, homoglyph substitutions, URL shortening, redirect chains, and content changes. These experiments would clarify whether the dominant signals remain useful when attackers deliberately manipulate the properties represented in the training data.')
para('A second extension is to compare three operational modes: URL-only classification before a page is loaded, safe post-fetch classification using webpage features, and a two-stage design that escalates only uncertain cases. Reporting calibration curves, selective-prediction coverage, latency percentiles, and analyst review outcomes would make the resulting study more useful for cybersecurity operations than a single accuracy figure.')

heading('7 Conclusion')
para('PhishGuard AI provides a reproducible comparison of six phishing URL classifiers on the PhiUSIIL dataset, supported by standardized preprocessing, a common held-out test partition, evaluation artifacts, SHAP analysis, and an interactive application. The tree ensembles provide the strongest speed-performance trade-off in the recorded benchmark. The project is a solid basis for further research, provided that its exceptional in-dataset scores are validated under realistic temporal, domain, and adversarial shifts and that its class-label presentation is corrected before end-user use.')

heading('References')
refs=[
    '[1] A. Prasad and S. Chandra, "PhiUSIIL Phishing URL (Website) [Dataset]," UCI Machine Learning Repository, 2024, doi: 10.1016/j.cose.2023.103545.',
    '[2] A. Prasad and S. Chandra, "PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning," Computers and Security, vol. 136, art. 103545, 2024, doi: 10.1016/j.cose.2023.103545.',
    '[3] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," Advances in Neural Information Processing Systems, vol. 30, 2017.',
    '[4] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016, pp. 785-794.',
    '[5] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," Advances in Neural Information Processing Systems, vol. 30, 2017.'
]
for x in refs:
    p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.22); p.paragraph_format.first_line_indent=Inches(-.22); p.paragraph_format.line_spacing=1.05; p.paragraph_format.space_after=Pt(4); p.add_run(x)
doc.save(OUT)
print(OUT)
