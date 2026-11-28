import os
import re
import shutil
import docx
from docx.shared import Pt

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(_HERE, "..", "..")) if os.path.basename(_HERE) == "revision_scripts" else _HERE
ART_DIR = os.environ.get("AGY_ART_DIR", os.path.join(BASE_DIR, "submission_files"))
SUB_DIR = os.path.join(BASE_DIR, "submission_files")
DL_DIR = os.path.join(os.path.expanduser("~"), "Downloads")
REPO_MS_DIR = os.path.join(BASE_DIR, "repo", "manuscript") if os.path.exists(os.path.join(BASE_DIR, "repo")) else os.path.abspath(os.path.join(_HERE, "..", "manuscript"))
os.makedirs(SUB_DIR, exist_ok=True)
os.makedirs(REPO_MS_DIR, exist_ok=True)

def clean_latex_and_md(txt):
    t = txt.strip()
    t = re.sub(r'\\text\{([^}]*)\}', r'\1', t)
    t = re.sub(r'\\hat\{\\beta\}_\{([^}]*)\}', r'β_\1', t)
    t = t.replace(r'\rho', 'ρ').replace(r'\tau^2', 'τ²').replace(r'\tau', 'τ')
    t = t.replace(r'\chi^2', 'χ²').replace(r'\Delta', 'Δ').replace(r'\beta', 'β')
    t = t.replace(r'\ge', '≥').replace(r'\le', '≤').replace(r'\times', '×').replace(r'\pm', '±')
    t = t.replace(r'\log_2', 'log2').replace(r'I^2', 'I²')
    t = re.sub(r'\^\{([^}]*)\}', r'(\1)', t)
    t = re.sub(r'_\{([^}]*)\}', r'_\1', t)
    t = t.replace('--', '–')
    t = t.replace('$', '')
    t = re.sub(r'\*\*([^*]+)\*\*', r'\1', t)
    t = re.sub(r'\*([^*]+)\*', r'\1', t)
    t = re.sub(r'`([^`]+)`', r'\1', t)
    return t

def md_to_docx(md_path, docx_path):
    doc = docx.Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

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
                        tbl.cell(i, j).text = clean_latex_and_md(val)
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
            doc.add_heading(clean_latex_and_md(s[2:]), level=1)
        elif s.startswith("## "):
            doc.add_heading(clean_latex_and_md(s[3:]), level=2)
        elif s.startswith("### "):
            doc.add_heading(clean_latex_and_md(s[4:]), level=3)
        else:
            doc.add_paragraph(clean_latex_and_md(s))

    if in_table:
        flush_table()

    doc.save(docx_path)
    print(f"Saved Word document: {docx_path}", flush=True)

if __name__ == "__main__":
    dl_ms_md = os.path.join(DL_DIR, "Revised_Manuscript_PONE-D-26-45676 (1).md")
    dl_resp_md = os.path.join(DL_DIR, "Response_to_Reviewers_PONE-D-26-45676 (1).md")
    art_ms_md = os.path.join(ART_DIR, "Revised_Manuscript_PONE-D-26-45676.md")
    art_resp_md = os.path.join(ART_DIR, "Response_to_Reviewers_PONE-D-26-45676.md")

    shutil.copy2(dl_ms_md, art_ms_md)
    shutil.copy2(dl_resp_md, art_resp_md)
    shutil.copy2(dl_ms_md, os.path.join(SUB_DIR, "Revised_Manuscript_PONE-D-26-45676.md"))
    shutil.copy2(dl_resp_md, os.path.join(SUB_DIR, "Response_to_Reviewers_PONE-D-26-45676.md"))

    ms_docx_sub = os.path.join(SUB_DIR, "Revised_Manuscript_Clean_PONE-D-26-45676.docx")
    resp_docx_sub = os.path.join(SUB_DIR, "Response_to_Reviewers_PONE-D-26-45676.docx")
    md_to_docx(art_ms_md, ms_docx_sub)
    md_to_docx(art_resp_md, resp_docx_sub)

    shutil.copy2(ms_docx_sub, os.path.join(REPO_MS_DIR, "Manuscript.docx"))
    try:
        shutil.copy2(ms_docx_sub, os.path.join(DL_DIR, "Revised_Manuscript_Clean_PONE-D-26-45676 (1).docx"))
        shutil.copy2(resp_docx_sub, os.path.join(DL_DIR, "Response_to_Reviewers_PONE-D-26-45676 (1).docx"))
    except PermissionError:
        pass
    print("Synced all Markdown and Word files to submission_files and repo/manuscript.", flush=True)
