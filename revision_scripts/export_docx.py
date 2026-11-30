import os
import re
import shutil
import docx
from docx.shared import Pt

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(_HERE, "..", "..")) if os.path.basename(_HERE) == "revision_scripts" else _HERE
ART_DIR = os.environ.get("AGY_ART_DIR", os.path.join(BASE_DIR, "submission_files"))
SUB_DIR = os.path.join(BASE_DIR, "submission_files")
REPO_MS_DIR = os.path.join(BASE_DIR, "repo", "manuscript") if os.path.exists(os.path.join(BASE_DIR, "repo")) else os.path.abspath(os.path.join(_HERE, "..", "manuscript"))
os.makedirs(SUB_DIR, exist_ok=True)
os.makedirs(REPO_MS_DIR, exist_ok=True)

def pre_clean_math(txt):
    t = txt.strip()
    # Replace escaped asterisk at start of footnote
    t = t.replace(r'\*', '*')
    t = t.replace(r'\%', '%')
    t = t.replace(r'\{', '{').replace(r'\}', '}')
    # Replace \text{...} with inner content
    t = re.sub(r'\\text\{([^}]*)\}', r'\1', t)
    # Replace \bar{r} and \hat{\beta}
    t = t.replace(r'\bar{r}', 'r\u0304')
    t = t.replace(r'\hat{\beta}', '\u03b2\u0302')
    # Replace Greek & math operators
    t = t.replace(r'\rho', 'ρ').replace(r'\tau', 'τ').replace(r'\beta', 'β')
    t = t.replace(r'\chi', 'χ').replace(r'\Delta', 'Δ')
    t = t.replace(r'\ge', '≥').replace(r'\le', '≤').replace(r'\times', '×').replace(r'\pm', '±')
    t = t.replace(r'\approx', '≈').replace(r'\to', '→').replace(r'\sum', 'Σ').replace(r'\mathbb{I}', 'I')
    t = t.replace(r'\in', '∈').replace(r'\log', 'log')
    t = t.replace('--', '–')
    # Replace minus sign inside math blocks $...$ before numbers or variables
    def fix_math_span(m):
        s = m.group(1)
        s = re.sub(r'(?<![a-zA-Z])-(?=[0-9a-zA-Z\\])', '−', s)
        s = s.replace(' - ', ' − ')
        return s
    t = re.sub(r'\$([^$]+)\$', fix_math_span, t)
    t = t.replace('$', '')
    # Strip markdown bold/italic/code markers
    t = re.sub(r'\*\*([^*]+)\*\*', r'\1', t)
    t = re.sub(r'(?<!^)\*([^*]+)\*', r'\1', t)
    t = re.sub(r'`([^`]+)`', r'\1', t)
    return t

# Tokenize into normal text, superscript ^{...} or ^x, and subscript _{...} or _x (ONLY standalone math symbols, NEVER filenames/study IDs!)
MATH_SUB_SUP_RE = re.compile(
    r'(\^\{[^}]+\}|\^[0-9\+\-−]+|_\{[^}]+\}|(?<=\blog)_[0-9]+(?![a-zA-Z0-9_])|(?<=[^a-zA-Z0-9_][τβχqIrn\u0302\u0304])_[0-9a-zA-Z]+(?![a-zA-Z0-9_]))'
)

def add_formatted_runs(paragraph, raw_text):
    t = pre_clean_math(raw_text)
    pos = 0
    for m in MATH_SUB_SUP_RE.finditer(t):
        if m.start() > pos:
            paragraph.add_run(t[pos:m.start()])
        tok = m.group(0)
        if tok.startswith('^'):
            val = tok[2:-1] if tok.startswith('^{') else tok[1:]
            val = val.replace('-', '−')
            r = paragraph.add_run(val)
            r.font.superscript = True
        elif tok.startswith('_'):
            val = tok[2:-1] if tok.startswith('_{') else tok[1:]
            r = paragraph.add_run(val)
            r.font.subscript = True
        pos = m.end()
    if pos < len(t):
        paragraph.add_run(t[pos:])

def add_line_and_page_numbers(doc):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    for section in doc.sections:
        sectPr = section._sectPr
        lnNum = OxmlElement("w:lnNumType")
        lnNum.set(qn("w:countBy"), "1")
        lnNum.set(qn("w:restart"), "newPage")
        sectPr.append(lnNum)
        # Add page number to footer
        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = docx.enum.text.WD_ALIGN_PARAGRAPH.CENTER
        run = fp.add_run()
        fld1 = OxmlElement("w:fldChar")
        fld1.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = " PAGE "
        fld2 = OxmlElement("w:fldChar")
        fld2.set(qn("w:fldCharType"), "end")
        run._r.append(fld1)
        run._r.append(instr)
        run._r.append(fld2)


def md_to_docx(md_path, docx_path, add_numbers=False):
    doc = docx.Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    if add_numbers:
        add_line_and_page_numbers(doc)

    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    in_table = False
    table_rows = []

    def flush_table():
        nonlocal in_table, table_rows
        if not table_rows:
            in_table = False
            return
        data_rows = [r for r in table_rows if not all(re.match(r'^[:\-]+$', c.strip()) for c in r if c.strip())]
        if data_rows:
            n_cols = max(len(r) for r in data_rows)
            tbl = doc.add_table(rows=len(data_rows), cols=n_cols)
            tbl.style = "Table Grid"
            for i, r in enumerate(data_rows):
                for j, val in enumerate(r):
                    if j < n_cols:
                        cell = tbl.cell(i, j)
                        cell.text = ""
                        p = cell.paragraphs[0]
                        add_formatted_runs(p, val)
        table_rows = []
        in_table = False

    for line in lines:
        s = line.rstrip("\r\n")
        if s.startswith("|") and s.endswith("|"):
            in_table = True
            cols = [c.strip() for c in s.strip("|").split("|")]
            table_rows.append(cols)
            continue
        elif in_table:
            flush_table()

        if not s or s == "---":
            continue
        if s.startswith("# "):
            p = doc.add_heading("", level=1)
            add_formatted_runs(p, s[2:])
        elif s.startswith("## "):
            p = doc.add_heading("", level=2)
            add_formatted_runs(p, s[3:])
        elif s.startswith("### "):
            p = doc.add_heading("", level=3)
            add_formatted_runs(p, s[4:])
        else:
            s_clean = re.sub(r'^\s*\*\s+', '', s)
            s_clean = re.sub(r'^\s*[0-9]+\.\s+', '', s_clean) if not s.startswith("1. Bray") and not re.match(r'^[0-9]+\.\s+[A-Z][a-z]+ [A-Z]', s) else s
            p = doc.add_paragraph()
            add_formatted_runs(p, s_clean)

    if in_table:
        flush_table()

    doc.save(docx_path)
    print(f"Saved Word document: {docx_path}", flush=True)

if __name__ == "__main__":
    art_ms_md = os.path.join(ART_DIR, "Revised_Manuscript_PONE-D-26-45676.md")
    art_resp_md = os.path.join(ART_DIR, "Response_to_Reviewers_PONE-D-26-45676.md")

    shutil.copy2(art_ms_md, os.path.join(SUB_DIR, "Revised_Manuscript_PONE-D-26-45676.md"))
    shutil.copy2(art_resp_md, os.path.join(SUB_DIR, "Response_to_Reviewers_PONE-D-26-45676.md"))

    ms_docx_sub = os.path.join(SUB_DIR, "Revised_Manuscript_Clean_PONE-D-26-45676.docx")
    resp_docx_sub = os.path.join(SUB_DIR, "Response_to_Reviewers_PONE-D-26-45676.docx")
    md_to_docx(art_ms_md, ms_docx_sub, add_numbers=True)
    md_to_docx(art_resp_md, resp_docx_sub, add_numbers=False)

    shutil.copy2(ms_docx_sub, os.path.join(REPO_MS_DIR, "Manuscript.docx"))
    print("Synced clean Markdown and Word files to submission_files and repo/manuscript/Manuscript.docx.", flush=True)
