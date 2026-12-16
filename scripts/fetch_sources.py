"""Download the 10 source texts (5 laws x AR/FR) into data/raw/<code>/<lang>.pdf|.txt.

Every source is public and listed in SOURCES with its URL; data/laws.json gets the source_url,
version_date and a version note per language. Two texts are not plain PDFs:

- code_statut_personnel/fr.txt   jurisitetunisie.com publishes the CSP as HTML pages (one per
                                 chapter): article text only is kept, struck-out (repealed)
                                 wording and editorial notes ("Modifié par la loi ...") dropped.
- loi_2004_63/ar.txt             the INPDP collection (mjs.tn) prints the law in 3 columns
                                 (AR | EN | FR): only the Arabic column of pages 3-45 is kept,
                                 cut after the law's closing formula.

python scripts/fetch_sources.py            # download what is missing
python scripts/fetch_sources.py --force    # re-download everything
then: python scripts/ingest_all.py
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import unicodedata
import urllib.parse
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (TN-LAW course project; source download)"}
LS = "https://legislation-securite.tn/wp-content/uploads/sites/5/"
JURISITE_CSP = "https://www.jurisitetunisie.com/tunisie/codes/csp/"
INPDP_PDF = "https://www.mjs.tn/images/pdf/archive/1.pdf"

# (code, lang) -> source. kind: pdf (saved as is) | csp_html | inpdp_ar_column
SOURCES = {
    ("constitution_2014", "ar"): {"kind": "pdf", "url": LS + "2023/11/دستور-الجمهورية-التونسية.pdf",
                                  "version_date": "2014-01-27",
                                  "note": "legislation-securite.tn copy; a few article numbers are missing from the text layer and are inferred (previous + 1)."},
    ("constitution_2014", "fr"): {"kind": "pdf", "url": LS + "2023/11/Constitution-du-27-Janvier-2014.pdf",
                                  "version_date": "2014-01-27", "note": "legislation-securite.tn (French translation)."},
    ("constitution_2022", "ar"): {"kind": "pdf",
                                  "url": LS + "2022/08/دستور-الجمهورية-التونسية-الصادر-في-25-جويلية-2022.pdf",
                                  "version_date": "2022-08-18", "note": "Text published in the JORT of 18 August 2022."},
    ("constitution_2022", "fr"): {"kind": "pdf",
                                  "url": "https://biblioteka.sejm.gov.pl/wp-content/uploads/2023/02/Tunezja_francuski_pdf_2022.pdf",
                                  "version_date": "2022-08-18",
                                  "note": "JORT special issue of 18 August 2022, 'traduction française pour information'."},
    ("code_travail", "ar"): {"kind": "pdf", "url": "https://wrcati.cawtar.org/assets/documents/pdf/CT.pdf",
                             "version_date": "2004",
                             "note": "Imprimerie officielle edition 2004 (CAWTAR copy). Does not include later amendments (e.g. 2025 law on employment contracts / subcontracting)."},
    ("code_travail", "fr"): {"kind": "pdf",
                             "url": "https://a-mla.org/sites/default/files/amla-import/Microsoft%20Word%20-%20Ctrav.doc_0.pdf",
                             "version_date": "2010",
                             "note": "Imprimerie officielle edition 2010 (a-mla.org copy): newer than the Arabic 2004 edition, amended articles may differ."},
    ("code_statut_personnel", "ar"): {"kind": "pdf",
                                      "url": "https://wrcati.cawtar.org/assets/documents/pdf/CodeStatutPersonnelCSP.pdf",
                                      "version_date": "",
                                      "note": "CAWTAR copy, OLD consolidation: art. 5 (marriage age 20/17) and art. 153 (majority 20) predate the 2007 and 2010 reforms (18)."},
    ("code_statut_personnel", "fr"): {"kind": "csp_html", "url": JURISITE_CSP + "Menu-2.html",
                                      "version_date": "",
                                      "note": "jurisitetunisie.com HTML, struck-out text removed. Some articles still show pre-2007 wording (art. 5)."},
    ("loi_2004_63", "ar"): {"kind": "inpdp_ar_column", "url": INPDP_PDF, "version_date": "2004-07-27",
                            "note": "INPDP 'Recueil de la protection des données personnelles' (Aug. 2019), Arabic column."},
    ("loi_2004_63", "fr"): {"kind": "pdf",
                            "url": LS + "2023/11/Loi-n°-2004-63-du-27-Juillet-2004-Fr.pdf",
                            "version_date": "2004-07-27", "note": "legislation-securite.tn."},
}


def _get(url: str, session: requests.Session) -> bytes:
    parts = urllib.parse.urlsplit(url)
    url = urllib.parse.urlunsplit(parts._replace(path=urllib.parse.quote(parts.path, safe="/%")))
    r = session.get(url, timeout=180)
    r.raise_for_status()
    return r.content


# --- code du statut personnel, French (HTML) -------------------------------------------------
_NOTE_RE = re.compile(
    r"^(?:\s*(?:(?:Modifi|Ajout|Abrog|Compl[ée]t|Remplac|Ratifi)\w*\s+par\s+[^.]*?(?:\d{4}|\d{2,3}-\d+)[^.]*\.+"
    r"|(?:Les |Le )?(?:paragraphes?|alin[ée]as?|termes?)\b[^.]*?\b(?:ajout|modifi|abrog|remplac)\w*\s+par\s+[^.]*?\d{4}[^.]*\.+)\s*)+",
    re.I)
_CSP_HEADER_RE = re.compile(r"C\s?ode\s+du\s+S\s?tatut\s+P\s?ersonnel", re.I)


def csp_page_text(page_html: str) -> str:
    """Article text of one jurisitetunisie CSP page, one 'Article N. - ...' line per article."""
    s = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", "", page_html)
    s = re.sub(r"(?is)<a [^>]*>\s*Note\s*</a>", "", s)
    s = re.sub(r"(?is)<(del|s|strike)\b[^>]*>.*?</\1>", " ", s)          # repealed wording
    t = html.unescape(re.sub(r"<[^>]+>", " ", s)).replace("\xa0", " ")
    t = re.sub(r"\s+", " ", t)
    t = _CSP_HEADER_RE.split(t, maxsplit=1)[-1].split("/ Codes et lois en texte intégral")[0]
    t = re.sub(r"\bNote\b|[⧓⧔⧕]|-->", " ", t)
    t = re.sub(r"\bArticle\s+(Premier|premier|\d+)\s*((?:bis|ter|quater)\b)?\s*[.\-–]*\s*",
               lambda m: f"\nArticle {m.group(1)}{' ' + m.group(2) if m.group(2) else ''}. - ", t)
    t = re.sub(r"\s+(Livre (?:[IVXL]+|premier)\b|Titre [IVXL]+\b|Chapitre [IVXL]+\b|Section [IVXL]+\b)", r"\n\1", t)
    out = []
    for line in t.split("\n"):
        m = re.match(r"(Article \S+(?: (?:bis|ter|quater))?\. - )(.*)", line)
        out.append(m.group(1) + _NOTE_RE.sub("", m.group(2)).lstrip(". ") if m else line)
    return "\n".join(re.sub(r"\s+([.,;:])", r"\1", ln).strip() for ln in out if ln.strip(" ."))


def fetch_csp_fr(session: requests.Session) -> str:
    """Crawl the CSP table of contents (Menu-2*.html -> CspNNNN.htm, breadth-first, same folder
    only) and join the article pages in page-number order."""
    skip = {"Menu.html", "Csp2000.htm", "Csp1001.htm"}  # home, chronological table, promulgation
    texts: dict[str, str] = {}
    queue, seen = ["Menu-2.html"], {"Menu-2.html"}
    while queue:
        name = queue.pop(0)
        text = _get(JURISITE_CSP + name, session).decode("utf-8", "replace")
        time.sleep(1)  # be polite
        if name.lower().startswith("csp"):
            texts[name] = text
        for link in re.findall(r'href="([^"/:#?]+\.html?)"', text):
            if link not in seen and link not in skip and link.startswith(("Menu-2", "Csp", "csp")):
                seen.add(link)
                queue.append(link)
    return "\n".join(csp_page_text(texts[p]) for p in sorted(texts))


# --- loi 2004-63, Arabic (3-column INPDP collection) -----------------------------------------
def extract_inpdp_ar(pdf_bytes: bytes, first_page: int = 3, last_page: int = 45) -> str:
    """Arabic column (right third) of the law's pages, cut after its closing formula."""
    import pymupdf

    from src.ingestion.parser import clean_text, fix_lam_alef, fix_reversed_arabic

    out = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc.pages(first_page - 1, last_page):
            width, height = page.rect.width, page.rect.height
            for b in sorted(page.get_text("blocks"), key=lambda b: (round(b[1]), -b[0])):
                t = unicodedata.normalize("NFKC", b[4]).strip()
                if t and b[0] > width * 0.62 and b[3] < height - 30:   # AR column, no footer
                    out.append(t)
    text = clean_text(fix_lam_alef(fix_reversed_arabic("\n".join(out))))
    lines = text.splitlines()
    # the preamble quotes constitution art. 24 ("الفصل 24"): the law starts at "الفصل الأول"
    first = next((i for i, ln in enumerate(lines) if re.match(r"^الفصل\s*الأو?ّ?ل", ln)), 0)
    lines = lines[first:]
    start = next((i for i, ln in enumerate(lines) if re.match(r"^الفصل\s*105\b", ln)), None)
    if start is not None:   # closing formula "تونس في 27 جويلية 2004" ends the law
        end = next((i for i in range(start, len(lines)) if re.search(r"تونس في\s*27", lines[i])), None)
        if end is not None:
            lines = lines[:end + 1]
    return "\n".join(lines) + "\n"


# --- main ------------------------------------------------------------------------------------
def fetch(code: str, lang: str, src: dict, raw_dir: Path, force: bool, session: requests.Session) -> str:
    folder = raw_dir / code
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (f"{lang}.pdf" if src["kind"] == "pdf" else f"{lang}.txt")
    other = folder / (f"{lang}.txt" if target.suffix == ".pdf" else f"{lang}.pdf")
    if target.is_file() and not force:
        return f"exists   {target.relative_to(raw_dir)}"
    if src["kind"] == "pdf":
        data = _get(src["url"], session)
        if not data.startswith(b"%PDF"):
            raise ValueError(f"not a PDF: {src['url']}")
        target.write_bytes(data)
    elif src["kind"] == "csp_html":
        target.write_text(fetch_csp_fr(session), encoding="utf-8")
    elif src["kind"] == "inpdp_ar_column":
        target.write_text(extract_inpdp_ar(_get(src["url"], session)), encoding="utf-8")
    if other.is_file():   # .pdf wins over .txt in the pipeline: remove a stale twin
        other.unlink()
    return f"saved    {target.relative_to(raw_dir)}  ({target.stat().st_size // 1024} KB)"


def update_laws_json(path: Path = config.LAWS_PATH) -> None:
    laws = json.loads(path.read_text(encoding="utf-8"))
    for law in laws:
        for lang in config.LANGS:
            src = SOURCES.get((law["law_id"], lang))
            if not src:
                continue
            law.setdefault("source_url", {})[lang] = src["url"]
            law.setdefault("version_date", {})[lang] = src["version_date"]
            law.setdefault("source_note", {})[lang] = src["note"]
    path.write_text(json.dumps(laws, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--force", action="store_true", help="re-download files that already exist")
    p.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    args = p.parse_args()
    session = requests.Session()
    session.headers.update(UA)
    failed = []
    for (code, lang), src in SOURCES.items():
        try:
            print(f"{code:<22} {lang}  {fetch(code, lang, src, args.raw_dir, args.force, session)}")
        except Exception as e:  # noqa: BLE001 - report and continue with the other texts
            failed.append(f"{code}/{lang}")
            print(f"{code:<22} {lang}  FAILED: {e}")
    update_laws_json()
    print("data/laws.json: source_url, version_date, source_note updated")
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
