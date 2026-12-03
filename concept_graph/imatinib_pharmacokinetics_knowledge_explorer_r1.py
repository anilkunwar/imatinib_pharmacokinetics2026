# --------------------------------------------------------------
# Imatinib Pharmacokinetics Harvester – FULL-TEXT CSV EDITION
# ✅ Domain: Imatinib PK (Ka, Vd, CL) & Phantom Data Mitigation
# ✅ Fixed: Metadata stored after search (not only after download)
# ✅ Fixed: Syntax error in create_zip_from_db
# ✅ Fixed: INSERT OR REPLACE no longer wipes download state
# ✅ NEW: backfill_missing_fulltexts() so CSV export carries Full Text
# ✅ NEW: Full-text coverage verification in UI
# ✅ NEW: Candidate PK Value snippet extraction for QtNER bridging
# --------------------------------------------------------------

import os
import re
import struct
import sqlite3
import json
import io
import zipfile
import logging
import time
import datetime
from datetime import datetime
import hashlib
import gc
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import pandas as pd
import numpy as np
import fitz  # PyMuPDF
import requests
import arxiv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import concurrent.futures
import streamlit as st

# Optional ML/NLP imports
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    from tenacity import retry, stop_after_attempt, wait_exponential
    HAS_TENACITY = True
except ImportError:
    HAS_TENACITY = False


# ========================= ENVIRONMENT DETECTION =========================
def is_streamlit_cloud():
    if os.getenv("HOME") == "/home/appuser":
        return True
    if "streamlitapp.com" in os.getenv("HOSTNAME", ""):
        return True
    if os.getenv("IS_STREAMLIT_CLOUD", "false").lower() == "true":
        return True
    return False

IS_CLOUD = is_streamlit_cloud()


# ========================= PAGE CONFIGURATION =========================
if "page_config_set" not in st.session_state:
    st.set_page_config(
        page_title="Imatinib PK Harvester",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    st.session_state.page_config_set = True


# =================================================================
# -------------------------- DOMAIN-SPECIFIC TERM DEFINITIONS --------------------------
# Target: Imatinib Pharmacokinetics (Ka, Vd, CL)

PK_TERMS = {
    'absorption rate constant', 'ka', 'volume of distribution', 'vd', 
    'systemic clearance', 'cl', 'half-life', 't1/2', 'bioavailability', 
    'pharmacokinetics', 'pk', 'compartmental', 'non-compartmental', 'nca'
}

MATERIAL_TERMS = {
    'imatinib', 'gleevec', 'sti571', 'chronic myeloid leukemia', 'cml', 
    'tyrosine kinase inhibitor', 'tki', 'plasma concentration', 'auc', 'cmax', 'tmax'
}

# Regex for PK units to pair with numbers
PK_UNIT_PATTERN = re.compile(
    r'\d+(?:\.\d+)?(?:\s*[x×]\s*10\s*[-−]?\s*\d+)?\s*'
    r'(?:L/h|L/kg|mg/L|µg/mL|ng/mL|h-1|h⁻¹|1/h|L|mg|µg|ng|mL/min/kg)', 
    re.IGNORECASE
)

PK_TERM_PATTERN = re.compile(
    r'absorption\s+rate|volume\s+of\s+distribution|systemic\s+clearance|'
    r'\bka\b|\bvd\b|\bcl\b|half[-\s]?life|bioavailability|cmax|auc', 
    re.IGNORECASE
)


# -------------------------- DIRECTORY AND DATABASE CONFIGURATION --------------------------
if IS_CLOUD:
    DB_DIR = "/tmp"
    st.info("🌐 Running on Streamlit Cloud: Using temporary storage")
else:
    DB_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "imatinib_pk_data")
    os.makedirs(DB_DIR, exist_ok=True)

METADATA_DB    = os.path.join(DB_DIR, "imatinib_pk_metadata.db")
UNIVERSE_DB    = os.path.join(DB_DIR, "imatinib_pk_universe.db")
PDF_STORAGE_DB = os.path.join(DB_DIR, "imatinib_pk_pdfs.db")

TEMP_DIR = os.path.join(DB_DIR, "temp")
os.makedirs(TEMP_DIR, exist_ok=True)

log_file = os.path.join(DB_DIR, "imatinib_pk_query.log")
logging.basicConfig(filename=log_file, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# -------------------------- SESSION STATE DEFAULTS --------------------------
DEFAULT_STATE = {
    "log_buffer": [],
    "processing": False,
    "search_results": None,
    "relevant_papers": None,
    "downloaded_pdfs": {},
    "zip_buffer": None,
    "processing_time": 0.0,
    "db_stats": {},
    "search_session_id": None,
    "temp_files": [],
    "selected_papers": set(),
    "batch_download_index": 0,
}

for key, default_value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


# -------------------------- LOGGING UTILITY --------------------------
def update_log(message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{timestamp}] {message}"
    st.session_state.log_buffer.append(entry)
    if len(st.session_state.log_buffer) > 50:
        st.session_state.log_buffer.pop(0)
    logging.info(message)


# -------------------------- EMBEDDING UTILITIES (Optional) --------------------------
@st.cache_resource
def load_scibert():
    if not HAS_TRANSFORMERS:
        return None, None
    tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
    model = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")
    update_log("SciBERT model and tokenizer loaded from cache")
    return tokenizer, model

def get_embedding(text: str) -> Optional[np.ndarray]:
    if not HAS_TRANSFORMERS:
        return None
    tokenizer, model = load_scibert()
    if tokenizer is None:
        return None
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return 0.0
    denominator = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b) / denominator)


# -------------------------- DOMAIN-SPECIFIC TEXT ANALYSIS --------------------------
def analyze_pk_relevance(text: str) -> Dict[str, Any]:
    text_lower = text.lower()
    has_pk = any(term in text_lower for term in PK_TERMS)
    has_imatinib = any(term in text_lower for term in MATERIAL_TERMS)
    return {
        "pk_terms_present": bool(has_pk),
        "imatinib_present": bool(has_imatinib),
    }


# -------------------------- DATABASE MANAGER CLASS --------------------------
class DatabaseManager:
    def __init__(self):
        self.metadata_db = METADATA_DB
        self.universe_db = UNIVERSE_DB
        self.pdf_db = PDF_STORAGE_DB
        self.init_databases()
        update_log("Database manager initialized")

    def init_databases(self):
        # Metadata
        conn = sqlite3.connect(self.metadata_db)
        c = conn.cursor()
        c.execute("""CREATE TABLE IF NOT EXISTS papers (
            id TEXT PRIMARY KEY, arxiv_id TEXT UNIQUE, title TEXT NOT NULL, authors TEXT,
            year INTEGER, categories TEXT, abstract TEXT, pdf_url TEXT, published_date TEXT,
            updated_date TEXT, doi TEXT, journal_ref TEXT, relevance_score REAL,
            matched_terms TEXT, download_status TEXT, pdf_stored BOOLEAN DEFAULT 0,
            fulltext_stored BOOLEAN DEFAULT 0, pdf_size INTEGER, download_time TIMESTAMP,
            enhanced_relevance_score REAL, pk_terms_present BOOLEAN, imatinib_present BOOLEAN,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_year ON papers(year)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_score ON papers(relevance_score)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_status ON papers(download_status)")
        conn.commit()
        conn.close()

        # Full-text
        conn = sqlite3.connect(self.universe_db)
        c = conn.cursor()
        c.execute("""CREATE TABLE IF NOT EXISTS papers_fulltext (
            paper_id TEXT PRIMARY KEY, title TEXT, abstract TEXT, full_text TEXT,
            text_hash TEXT UNIQUE, word_count INTEGER, page_count INTEGER,
            extraction_status TEXT, extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
        c.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts
            USING fts5(paper_id, title, abstract, full_text, tokenize='porter')""")
        conn.commit()
        conn.close()

        # PDF Storage
        conn = sqlite3.connect(self.pdf_db)
        c = conn.cursor()
        c.execute("""CREATE TABLE IF NOT EXISTS pdf_storage (
            paper_id TEXT PRIMARY KEY, pdf_data BLOB NOT NULL, pdf_hash TEXT UNIQUE,
            original_url TEXT, file_size INTEGER, page_count INTEGER,
            stored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_pdf_hash ON pdf_storage(pdf_hash)")
        conn.commit()
        conn.close()

    def get_db_stats(self) -> Dict[str, Any]:
        stats = {}
        try:
            conn = sqlite3.connect(self.metadata_db)
            c = conn.cursor()
            c.execute("SELECT COUNT(*) FROM papers")
            stats['total_papers'] = c.fetchone()[0]
            c.execute("SELECT COUNT(*) FROM papers WHERE pdf_stored = 1")
            stats['pdfs_stored'] = c.fetchone()[0]
            c.execute("SELECT COUNT(*) FROM papers WHERE fulltext_stored = 1")
            stats['fulltext_stored'] = c.fetchone()[0]
            conn.close()

            conn = sqlite3.connect(self.universe_db)
            c = conn.cursor()
            c.execute("SELECT COUNT(*) FROM papers_fulltext")
            stats['fulltext_count'] = c.fetchone()[0]
            c.execute("SELECT SUM(word_count) FROM papers_fulltext")
            stats['total_words'] = c.fetchone()[0] or 0
            conn.close()
        except Exception as e:
            update_log(f"Error getting DB stats: {e}")
        return stats

    def store_paper_metadata(self, paper: Dict[str, Any]) -> bool:
        try:
            conn = sqlite3.connect(self.metadata_db)
            c = conn.cursor()
            row = c.execute(
                "SELECT download_status, pdf_stored, fulltext_stored, pdf_size, download_time, enhanced_relevance_score FROM papers WHERE id=?",
                (paper.get('id'),)
            ).fetchone()
            
            if row and row[1]:  # Preserve prior download state
                paper = {
                    **paper, 'download_status': row[0], 'pdf_stored': row[1],
                    'fulltext_stored': row[2], 'pdf_size': row[3], 'download_time': row[4],
                    'enhanced_relevance_score': row[5] if row[5] is not None else paper.get('enhanced_relevance_score', 0.0),
                }

            c.execute("""INSERT OR REPLACE INTO papers
                (id, arxiv_id, title, authors, year, categories, abstract, pdf_url, published_date,
                updated_date, doi, journal_ref, relevance_score, matched_terms, download_status,
                pdf_stored, fulltext_stored, pdf_size, download_time, enhanced_relevance_score,
                pk_terms_present, imatinib_present)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (paper.get('id'), paper.get('arxiv_id'), paper.get('title'), paper.get('authors'),
                 paper.get('year'), paper.get('categories'), paper.get('abstract'), paper.get('pdf_url'),
                 paper.get('published_date'), paper.get('updated_date'), paper.get('doi'), paper.get('journal_ref'),
                 paper.get('relevance_score'), paper.get('matched_terms'), paper.get('download_status'),
                 paper.get('pdf_stored', 0), paper.get('fulltext_stored', 0), paper.get('pdf_size', 0),
                 paper.get('download_time'), paper.get('enhanced_relevance_score'),
                 paper.get('pk_terms_present'), paper.get('imatinib_present')))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            update_log(f"Failed to store metadata for {paper.get('id')}: {e}")
            return False

    def store_pdf_data(self, paper_id: str, pdf_bytes: bytes, pdf_url: str) -> bool:
        try:
            pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()
            file_size = len(pdf_bytes)
            try:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                page_count = len(doc)
                doc.close()
            except:
                page_count = 0
                
            conn = sqlite3.connect(self.pdf_db)
            c = conn.cursor()
            c.execute("SELECT paper_id FROM pdf_storage WHERE pdf_hash = ?", (pdf_hash,))
            if c.fetchone():
                c.execute("UPDATE papers SET pdf_stored = 1, pdf_size = ? WHERE id = ?", (file_size, paper_id))
            else:
                c.execute("""INSERT OR REPLACE INTO pdf_storage (paper_id, pdf_data, pdf_hash, original_url, file_size, page_count)
                    VALUES (?, ?, ?, ?, ?, ?)""", (paper_id, sqlite3.Binary(pdf_bytes), pdf_hash, pdf_url, file_size, page_count))
                c.execute("UPDATE papers SET pdf_stored = 1, pdf_size = ? WHERE id = ?", (file_size, paper_id))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            update_log(f"Failed to store PDF for {paper_id}: {e}")
            return False

    def store_fulltext(self, paper_id: str, title: str, abstract: str, full_text: str, page_count: int = 0) -> bool:
        try:
            text_hash = hashlib.md5(full_text.encode()).hexdigest()
            word_count = len(full_text.split())
            
            conn = sqlite3.connect(self.universe_db)
            c = conn.cursor()
            c.execute("""INSERT OR REPLACE INTO papers_fulltext (paper_id, title, abstract, full_text, text_hash, word_count, page_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)""", (paper_id, title, abstract, full_text, text_hash, word_count, page_count))
            c.execute("""INSERT OR REPLACE INTO papers_fts (paper_id, title, abstract, full_text) VALUES (?, ?, ?, ?)""",
                (paper_id, title, abstract, full_text))
            conn.commit()
            conn.close()
            
            conn = sqlite3.connect(self.metadata_db)
            c = conn.cursor()
            c.execute("UPDATE papers SET fulltext_stored = 1 WHERE id = ?", (paper_id,))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            update_log(f"Failed to store full text for {paper_id}: {e}")
            return False

    def get_pdf(self, paper_id: str) -> Optional[bytes]:
        try:
            conn = sqlite3.connect(self.pdf_db)
            c = conn.cursor()
            c.execute("SELECT pdf_data FROM pdf_storage WHERE paper_id = ?", (paper_id,))
            result = c.fetchone()
            conn.close()
            return result[0] if result else None
        except Exception:
            return None

    def create_zip_from_db(self, paper_ids: List[str]) -> io.BytesIO:
        zip_buffer = io.BytesIO()
        try:
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                for paper_id in paper_ids:
                    pdf_data = self.get_pdf(paper_id)
                    if pdf_data:
                        conn = sqlite3.connect(self.metadata_db)
                        c = conn.cursor()
                        c.execute("SELECT title, authors, year FROM papers WHERE id = ?", (paper_id,))
                        meta = c.fetchone()
                        conn.close()
                        
                        if meta:
                            title = re.sub(r'[^\w\s-]', '', meta[0])[:80]
                            authors = meta[1].split(',')[0][:30] if meta[1] else 'unknown'
                            filename = f"{paper_id}_{authors}_{meta[2]}_{title}.pdf".replace(' ', '_')
                        else:
                            filename = f"{paper_id}.pdf"
                        zip_file.writestr(filename, pdf_data)
            zip_buffer.seek(0)
        except Exception as e:
            update_log(f"Failed to create ZIP: {e}")
        return zip_buffer


db_manager = DatabaseManager()


# -------------------------- PDF DOWNLOAD AND TEXT EXTRACTION --------------------------
def download_pdf_bytes(pdf_url: str) -> Optional[bytes]:
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    if HAS_TENACITY:
        @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
        def _download():
            session = requests.Session()
            session.mount('https://', HTTPAdapter(max_retries=3))
            response = session.get(pdf_url, headers=headers, timeout=30)
            response.raise_for_status()
            return response.content
        try:
            return _download()
        except Exception as e:
            update_log(f"Download failed for {pdf_url}: {e}")
            return None
    else:
        try:
            response = requests.get(pdf_url, headers=headers, timeout=30)
            response.raise_for_status()
            return response.content
        except Exception as e:
            return None

def extract_text_from_bytes(pdf_bytes: bytes) -> str:
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text = ""
        for page_num in range(min(50, len(doc))): # Limit to first 50 pages for PK papers
            text += doc[page_num].get_text()
        doc.close()
        return re.sub(r'\s+', ' ', text).strip()[:1000000]
    except Exception as e:
        return f"Error extracting text: {str(e)}"

def extract_candidate_pk_values(full_text: str, max_hits: int = 15) -> str:
    """Extract snippets containing PK terms adjacent to numerical values with units.
    This bridges the gap between raw full text and the QtNER pipeline."""
    if not full_text or full_text.startswith("Error"):
        return ""
    
    hits, seen = [], set()
    for m in PK_TERM_PATTERN.finditer(full_text):
        window = re.sub(r'\s+', ' ', full_text[max(0, m.start() - 100):m.end() + 200]).strip()
        vals = PK_UNIT_PATTERN.findall(window)
        if vals and window[:60] not in seen:
            seen.add(window[:60])
            hits.append(f"{window[:200]} [→ {', '.join(vals[:3])}]")
        if len(hits) >= max_hits:
            break
    return " || ".join(hits)

def handle_paper_download(paper: Dict[str, Any], manual_download: bool = False) -> Dict[str, Any]:
    paper_id = paper['id']
    if manual_download and paper_id in st.session_state.downloaded_pdfs:
        return paper
        
    try:
        update_log(f"Downloading PDF for {paper_id}...")
        pdf_bytes = download_pdf_bytes(paper['pdf_url'])
        if pdf_bytes is None or len(pdf_bytes) < 1024:
            paper['download_status'] = "Failed to download"
            return paper
            
        full_text = extract_text_from_bytes(pdf_bytes)
        pdf_stored = db_manager.store_pdf_data(paper_id, pdf_bytes, paper['pdf_url'])
        
        if not full_text.startswith("Error"):
            analysis = analyze_pk_relevance(full_text)
            paper['pk_terms_present'] = analysis['pk_terms_present']
            paper['imatinib_present'] = analysis['imatinib_present']
            
            # Optional embedding scoring
            if 'query_emb' in st.session_state and HAS_TRANSFORMERS:
                full_emb = get_embedding(full_text)
                sim1 = cosine_sim(st.session_state.query_emb, full_emb)
                sim2 = cosine_sim(st.session_state.key_emb, full_emb)
                paper['enhanced_relevance_score'] = round((0.7 * sim1 + 0.3 * sim2) * 100, 2)
                
            text_stored = db_manager.store_fulltext(paper_id, paper['title'], paper['abstract'], full_text)
        else:
            text_stored = False
            
        paper['pdf_stored'] = 1 if pdf_stored else 0
        paper['fulltext_stored'] = 1 if text_stored else 0
        paper['pdf_size'] = len(pdf_bytes)
        paper['download_time'] = datetime.now().isoformat()
        paper['download_status'] = "Successfully downloaded and stored"
        
        st.session_state.downloaded_pdfs[paper_id] = {'pdf_bytes': pdf_bytes, 'title': paper['title']}
        db_manager.store_paper_metadata(paper)
        update_log(f"✅ Successfully processed {paper_id}")
    except Exception as e:
        paper['download_status'] = f"Failed: {str(e)[:100]}"
        update_log(f"❌ Failed to process {paper_id}: {e}")
    return paper


@st.cache_data(ttl=3600)
def query_arxiv(query: str, categories: List[str], max_results: int, start_year: int, end_year: int) -> List[Dict[str, Any]]:
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=min(max_results * 2, 500), sort_by=arxiv.SortCriterion.Relevance)
    results = []
    
    for result in client.results(search):
        if not (any(cat in result.categories for cat in categories) and start_year <= result.published.year <= end_year):
            continue

        paper = {
            'id': result.entry_id.split('/')[-1], 'arxiv_id': result.entry_id, 'title': result.title,
            'authors': ', '.join(a.name for a in result.authors), 'year': result.published.year,
            'categories': ', '.join(result.categories), 'abstract': result.summary, 'pdf_url': result.pdf_url,
            'published_date': result.published.isoformat(), 'updated_date': result.updated.isoformat() if result.updated else result.published.isoformat(),
            'doi': result.doi if hasattr(result, 'doi') and result.doi else None,
            'journal_ref': getattr(result, 'journal_ref', None), 'relevance_score': 0.0, 'matched_terms': '',
            'download_status': 'Pending', 'pdf_stored': 0, 'fulltext_stored': 0, 'pdf_size': 0,
            'download_time': None, 'enhanced_relevance_score': 0.0, 'pk_terms_present': False, 'imatinib_present': False
        }

        text_lower = (paper['title'] + ' ' + paper['abstract']).lower()
        paper['matched_terms'] = '; '.join(sorted(t for t in (PK_TERMS | MATERIAL_TERMS) if t in text_lower))
        results.append(paper)
        if len(results) >= max_results:
            break
    return results[:max_results]


# -------------------------- SCOPUS-FORMAT EXPORT (Imatinib PK) --------------------------
SCOPUS_COLUMNS = [
    "Authors", "Author full names", "Title", "Year", "Source title", "Volume", "Issue",
    "Art. No.", "Page start", "Page end", "Cited by", "DOI", "Link", "Abstract",
    "Author Keywords", "Index Keywords", "Document Type", "Publication Stage", "Open Access", "Source", "EID",
]
EXTRA_COLUMNS = [
    "Full Text", "arXiv ID", "Categories", "PDF URL", "Journal Ref", "Relevance Score",
    "Enhanced Relevance Score", "Matched Terms", "Candidate PK Values", "Download Status",
    "PDF Stored", "Full Text Stored", "PDF Size (KB)", "Word Count",
]

def format_scopus_authors_short(authors_str: str) -> str:
    out = []
    for name in [a.strip() for a in (authors_str or '').split(',') if a.strip()]:
        parts = name.split()
        if len(parts) == 1: out.append(parts[0])
        else: out.append(f"{parts[-1]} {''.join(p[0].upper() for p in parts[:-1] if p)}")
    return '; '.join(out)

def format_scopus_authors_full(authors_str: str) -> str:
    out = []
    for name in [a.strip() for a in (authors_str or '').split(',') if a.strip()]:
        parts = name.split()
        if len(parts) >= 2: out.append(f"{parts[-1]}, {' '.join(parts[:-1])}")
        else: out.append(name)
    return '; '.join(out)

def export_pk_scopus_format(include_fulltext: bool = True, fulltext_char_limit: Optional[int] = None, only_with_fulltext: bool = False) -> io.BytesIO:
    try:
        conn = sqlite3.connect(db_manager.metadata_db)
        df_meta = pd.read_sql_query("SELECT * FROM papers", conn)
        conn.close()
        if df_meta.empty:
            return io.BytesIO()

        conn = sqlite3.connect(db_manager.universe_db)
        df_text = pd.read_sql_query("SELECT paper_id, full_text, word_count FROM papers_fulltext", conn)
        conn.close()
        text_map = {r['paper_id']: (r['full_text'], r['word_count']) for _, r in df_text.iterrows()}

        rows = []
        for _, r in df_meta.iterrows():
            full_text, word_count = text_map.get(r['id'], ("", 0))
            if only_with_fulltext and not full_text:
                continue
            ft = (full_text or "")[:fulltext_char_limit] if fulltext_char_limit else (full_text or "")

            arxiv_short = str(r.get('arxiv_id', '')).split('/abs/')[-1] or str(r.get('id', ''))
            abs_link = f"https://arxiv.org/abs/{arxiv_short}"
            corpus = ((r.get('abstract') or '') + ' ' + (full_text or '')).lower()
            index_kw = '; '.join(sorted(t for t in (PK_TERMS | MATERIAL_TERMS) if t in corpus))

            row = {
                "Authors": format_scopus_authors_short(r.get('authors') or ""),
                "Author full names": format_scopus_authors_full(r.get('authors') or ""),
                "Title": r.get('title') or "", "Year": r.get('year') or "",
                "Source title": r.get('journal_ref') or "arXiv", "Volume": "", "Issue": "",
                "Art. No.": "", "Page start": "", "Page end": "", "Cited by": "",
                "DOI": r.get('doi') or "", "Link": abs_link, "Abstract": r.get('abstract') or "",
                "Author Keywords": "", "Index Keywords": index_kw, "Document Type": "Article",
                "Publication Stage": "Final", "Open Access": "All Open Access", "Source": "arXiv",
                "EID": f"arxiv-{arxiv_short}",
                "Full Text": ft if include_fulltext else "",
                "arXiv ID": arxiv_short, "Categories": r.get('categories') or "",
                "PDF URL": r.get('pdf_url') or "", "Journal Ref": r.get('journal_ref') or "",
                "Relevance Score": r.get('relevance_score') or 0.0,
                "Enhanced Relevance Score": r.get('enhanced_relevance_score') or 0.0,
                "Matched Terms": r.get('matched_terms') or "",
                "Candidate PK Values": extract_candidate_pk_values(full_text),
                "Download Status": r.get('download_status') or "",
                "PDF Stored": r.get('pdf_stored') or 0, "Full Text Stored": r.get('fulltext_stored') or 0,
                "PDF Size (KB)": round((r.get('pdf_size') or 0) / 1024, 1), "Word Count": word_count or 0,
            }
            rows.append(row)

        df_out = pd.DataFrame(rows, columns=SCOPUS_COLUMNS + EXTRA_COLUMNS)
        df_out.index = range(1, len(df_out) + 1)
        output = io.BytesIO()
        df_out.to_csv(output, index=True, encoding='utf-8-sig')
        output.seek(0)
        update_log(f"Scopus-format CSV exported: {len(df_out)} rows")
        return output
    except Exception as e:
        update_log(f"Scopus-format export failed: {e}")
        return io.BytesIO()


# -------------------------- MAINTENANCE HELPERS --------------------------
def backfill_missing_fulltexts(limit: Optional[int] = None) -> int:
    conn = sqlite3.connect(db_manager.metadata_db)
    q = "SELECT * FROM papers WHERE (fulltext_stored = 0 OR fulltext_stored IS NULL) AND pdf_url IS NOT NULL"
    if limit: q += f" LIMIT {int(limit)}"
    df = pd.read_sql_query(q, conn)
    conn.close()
    if df.empty:
        update_log("Backfill: nothing to do — all rows already have full text")
        return 0

    papers = df.to_dict("records")
    total = len(papers)
    progress = st.progress(0)
    status = st.empty()
    ok = 0
    
    for i, paper in enumerate(papers, 1):
        status.text(f"⬇️ {i}/{total}: {str(paper.get('title',''))[:60]}…")
        try:
            updated = handle_paper_download(paper, manual_download=True)
            if updated.get('fulltext_stored'):
                ok += 1
        except Exception as e:
            update_log(f"Backfill error for {paper.get('id')}: {e}")
        progress.progress(i / total)
        
    progress.empty()
    status.empty()
    update_log(f"Backfill complete: {ok}/{total} papers now carry full text")
    return ok

def get_fulltext_coverage() -> Dict[str, int]:
    conn = sqlite3.connect(db_manager.metadata_db)
    total = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    with_pdf = conn.execute("SELECT COUNT(*) FROM papers WHERE pdf_stored = 1").fetchone()[0]
    with_ft_meta = conn.execute("SELECT COUNT(*) FROM papers WHERE fulltext_stored = 1").fetchone()[0]
    conn.close()

    conn = sqlite3.connect(db_manager.universe_db)
    with_ft_db = conn.execute("SELECT COUNT(*) FROM papers_fulltext").fetchone()[0]
    total_words = conn.execute("SELECT COALESCE(SUM(word_count), 0) FROM papers_fulltext").fetchone()[0]
    conn.close()

    return {"total": total, "with_pdf": with_pdf, "with_ft_metadata_flag": with_ft_meta, "with_ft_universe_rows": with_ft_db, "total_words": int(total_words or 0)}


# -------------------------- MAIN APPLICATION LAYOUT --------------------------
st.title("💊 Imatinib Pharmacokinetics Harvester – Mitigating Phantom Data")
st.markdown("""
**Advanced tool for searching, downloading, and extracting full-text pharmacokinetic (PK) data for Imatinib.**
Designed to feed the **Physics Concept Graph + QtNER** pipeline by ensuring every exported record has traceable, primary-source full text.
- **Smart Search**: Query arXiv for Imatinib PK parameters ($K_a$, $V_d$, $CL$)
- **Full-Text Extraction**: Extract text and flag candidate PK value snippets (number + unit)
- **Scopus-Format CSV Export**: Includes a dedicated **"Full Text"** column and **"Candidate PK Values"** column
- **Backfill Capability**: Automatically download and extract text for previously searched papers to ensure CSV completeness
""")

if IS_CLOUD:
    st.warning("⚠️ **Running on Streamlit Cloud**: Data is stored temporarily. Use 'Backfill Missing Full Texts' before exporting CSV.")

# -------------------------- SIDEBAR CONFIGURATION --------------------------
with st.sidebar:
    st.header("🔍 Search Configuration")
    default_query = '(abs:"imatinib" OR abs:"sti571" OR abs:"gleevec") AND (abs:"pharmacokinetics" OR abs:"clearance" OR abs:"volume of distribution" OR abs:"absorption rate")'
    query = st.text_area("Search Query", value=default_query, height=100)
    categories = st.multiselect("Categories", ["q-bio.QM", "q-bio.BM", "cs.LG", "stat.ML"], default=["q-bio.QM", "q-bio.BM"])
    
    current_year = datetime.now().year
    col1, col2 = st.columns(2)
    with col1: start_year = st.number_input("Start Year", 2000, current_year, 2 and current_year)
    with col2: end_year = st.number_input("End Year", start_year, current_year, current_year)
    
    max_results = st.slider("Maximum Results", 1, 200, 50)
    relevance_threshold = st.slider("Relevance Threshold (%)", 0, 100, 20)
    auto_download = st.checkbox("Auto-download PDFs", value=not IS_CLOUD, disabled=IS_CLOUD)

    if st.button("🔍 Search arXiv", type="primary", use_container_width=True):
        st.session_state.search_triggered = True
        
    if st.button("🔄 Reset Session", use_container_width=True):
        for key in list(st.session_state.keys()):
            if key not in ["page_config_set", "log_buffer"]:
                st.session_state[key] = DEFAULT_STATE[key]
        st.rerun()

# -------------------------- DASHBOARD & MAINTENANCE --------------------------
st.subheader("📊 Database & Full-Text Coverage")
cov = get_fulltext_coverage()
cov_cols = st.columns(4)
with cov_cols[0]: st.metric("Total Papers", cov["total"])
with cov_cols[1]: st.metric("PDFs Stored", cov["with_pdf"])
with cov_cols[2]: st.metric("Full Text Rows", cov["with_ft_universe_rows"])
with cov_cols[3]: st.metric("Total Words", f"{cov['total_words']:,}")

missing = max(0, cov["with_pdf"] - cov["with_ft_universe_rows"])
if missing > 0:
    st.info(f"ℹ️ {missing} paper(s) have a stored PDF but no extracted full text. Run **Backfill** before exporting CSV.")
elif cov["with_ft_universe_rows"] == 0 and cov["total"] > 0:
    st.warning("⚠️ No full text stored yet. Click **Backfill Missing Full Texts** to populate it.")
else:
    st.success("✅ Full text data is present — the Scopus CSV will carry it.")

bf_col1, bf_col2 = st.columns(2)
with bf_col1:
    if st.button("⬇️ Backfill Missing Full Texts", use_container_width=True, key="btn_backfill"):
        n = backfill_missing_fulltexts()
        st.success(f"Processed {n} paper(s) — re-export the Scopus CSV now.")
        st.rerun()


# -------------------------- SEARCH AND PROCESSING LOGIC --------------------------
if st.session_state.get('search_triggered'):
    st.session_state.search_triggered = False
    if not query.strip():
        st.error("Please enter a search query")
        st.stop()

    st.session_state.processing = True
    start_time = time.time()

    with st.spinner("🔍 Searching arXiv..."):
        papers = query_arxiv(query, categories, max_results, start_year, end_year)

    if not papers:
        st.warning("No papers found matching your criteria")
        st.session_state.processing = False
        st.stop()

    # Optional SciBERT scoring
    if HAS_TRANSFORMERS:
        with st.spinner("🧠 Computing SciBERT scores..."):
            query_emb = get_embedding(query)
            key_terms = "imatinib clearance volume distribution absorption rate ka vd cl"
            key_emb = get_embedding(key_terms)
            st.session_state.query_emb = query_emb
            st.session_state.key_emb = key_emb
            
            for paper in papers:
                text = paper['title'] + " " + paper['abstract']
                paper_emb = get_embedding(text)
                sim1 = cosine_sim(query_emb, paper_emb)
                sim2 = cosine_sim(key_emb, paper_emb)
                paper['relevance_score'] = round((0.7 * sim1 + 0.3 * sim2) * 100, 2)
                db_manager.store_paper_metadata(paper)
            papers.sort(key=lambda x: x['relevance_score'], reverse=True)
    else:
        for paper in papers:
            paper['relevance_score'] = 50.0 # Fallback score
            db_manager.store_paper_metadata(paper)

    relevant_papers = [p for p in papers if p['relevance_score'] >= relevance_threshold]
    if not relevant_papers:
        st.warning(f"No papers above {relevance_threshold}% relevance threshold")
        st.stop()

    st.success(f"Found **{len(relevant_papers)}** relevant papers")

    if auto_download and not IS_CLOUD:
        progress_bar = st.progress(0)
        status_text = st.empty()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(handle_paper_download, paper): i for i, paper in enumerate(relevant_papers)}
            completed = 0
            for future in concurrent.futures.as_completed(futures):
                idx = futures[future]
                relevant_papers[idx] = future.result()
                completed += 1
                progress_bar.progress(completed / len(relevant_papers))
                status_text.text(f"Processed {completed}/{len(relevant_papers)} papers")
        progress_bar.empty()
        status_text.empty()

    st.session_state.relevant_papers = relevant_papers
    st.session_state.processing_time = time.time() - start_time


# -------------------------- RESULTS DISPLAY AND EXPORT --------------------------
if st.session_state.get('relevant_papers'):
    papers = st.session_state.relevant_papers
    if "selected_papers" not in st.session_state:
        st.session_state.selected_papers = set()
    if "batch_download_index" not in st.session_state:
        st.session_state.batch_download_index = 0

    available_paper_ids = {p['id'] for p in papers if p.get('pdf_stored') or p['id'] in st.session_state.downloaded_pdfs}
    st.subheader(f"📄 Search Results ({len(papers)} papers)")

    # Batch Download Controls
    col_sel1, col_sel2, col_sel3 = st.columns([1, 1, 2])
    with col_sel1:
        if st.button("✓ Select All (with PDFs)"):
            st.session_state.selected_papers = available_paper_ids.copy()
    with col_sel2:
        if st.button("✗ Deselect All"):
            st.session_state.selected_papers.clear()
    with col_sel3:
        BATCH_SIZE = 20
        start_idx = st.session_state.batch_download_index
        end_idx = min(start_idx + BATCH_SIZE, len(papers))
        if start_idx < len(papers):
            if st.button(f"📥 Download Enable in Batch ({start_idx + 1}–{end_idx})"):
                with st.spinner("⬇️ Processing batch..."):
                    for i in range(start_idx, end_idx):
                        if not (papers[i].get('pdf_stored') or papers[i]['id'] in st.session_state.downloaded_pdfs):
                            papers[i] = handle_paper_download(papers[i], manual_download=True)
                    st.session_state.relevant_papers = papers
                    st.session_state.batch_download_index = end_idx
                    st.rerun()
        else:
            st.success("✅ All papers download-enabled!")

    # Display Papers
    for i, paper in enumerate(papers):
        pk_flag = "🟢" if paper.get('pk_terms_present') else "⚪"
        im_flag = "🔵" if paper.get('imatinib_present') else "⚪"
        can_select = paper['id'] in available_paper_ids
        
        with st.expander(f"**{paper['title']}** ({paper['year']}) - Score: {paper['relevance_score']}% | PK:{pk_flag} Imatinib:{im_flag}", expanded=i < 2):
            st.write(f"**Authors:** {paper['authors']}")
            st.write(f"**Matched Terms:** {paper['matched_terms']}")
            st.write(f"**Status:** {paper['download_status']}")
            
            col_a, col_b = st.columns(2)
            with col_a:
                if can_select:
                    new_selected = st.checkbox("Select for Export", value=paper['id'] in st.session_state.selected_papers, key=f"sel_{paper['id']}_{i}")
                    if new_selected: st.session_state.selected_papers.add(paper['id'])
                    else: st.session_state.selected_papers.discard(paper['id'])
            with col_b:
                pdf_bytes = st.session_state.downloaded_pdfs.get(paper['id'], {}).get('pdf_bytes') or db_manager.get_pdf(paper['id'])
                if pdf_bytes:
                    st.download_button("📥 Download PDF", pdf_bytes, file_name=f"{paper['id']}.pdf", mime="application/pdf", key=f"dl_{paper['id']}_{i}")
                elif not can_select:
                    if st.button("⬇️ Download Now", key=f"manual_{paper['id']}_{i}"):
                        papers[i] = handle_paper_download(paper, manual_download=True)
                        st.session_state.relevant_papers = papers
                        st.rerun()

    # Export Section
    st.divider()
    st.subheader("📤 Export Full-Text CSV & Bulk Data")
    export_cols = st.columns(3)
    paper_ids = [p['id'] for p in papers if p.get('pdf_stored') or p['id'] in st.session_state.downloaded_pdfs]
    selected_ids = list(st.session_state.selected_papers)

    # ZIP Export
    with export_cols[0]:
        if st.button("📦 Create ZIP of Selected PDFs"):
            ids = selected_ids if selected_ids else paper_ids
            if ids:
                with st.spinner("Creating ZIP..."):
                    st.session_state.zip_buffer = db_manager.create_zip_from_db(ids)
        if st.session_state.get('zip_buffer'):
            st.download_button("⬇️ Download ZIP", st.session_state.zip_buffer.getvalue(), "imatinib_pk_papers.zip", "application/zip", use_container_width=True)

    # CSV Export (The Core Deliverable)
    with export_cols[1]:
        include_ft = st.checkbox("Include Full Text column", value=True, key="csv_fulltext")
        limit = st.number_input("Full-text char limit (0 = no limit)", 0, 200000, 50000, key="csv_ft_limit")
        only_ft = st.checkbox("Only export rows with full text", value=True, key="csv_only_ft")
        
        cov_now = get_fulltext_coverage()
        st.caption(f"Full text available for {cov_now['with_ft_universe_rows']} / {cov_now['total']} rows.")
        
        buf = export_pk_scopus_format(include_fulltext=include_ft, fulltext_char_limit=(limit or None), only_with_fulltext=only_ft)
        if buf.getbuffer().nbytes > 0:
            st.download_button("📊 Download Scopus-Format CSV", buf.getvalue(), "imatinib_pk_metadatabase.csv", "text/csv", use_container_width=True)
            if include_ft and cov_now['with_ft_universe_rows'] == 0:
                st.warning("⚠️ Full Text column will be empty. Run **Backfill Missing Full Texts** above first.")
        else:
            st.caption("No metadata rows to export yet.")

    # Database Backup
    with export_cols[2]:
        st.write("**Raw Database Files**")
        for label, path in [("Metadata DB", db_manager.metadata_db), ("Fulltext DB", db_manager.universe_db), ("PDF DB", db_manager.pdf_db)]:
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    st.download_button(label, f.read(), os.path.basename(path), "application/octet-stream", use_container_width=True, key=f"db_{label}")

st.divider()
st.caption(f"**Imatinib PK Harvester** | Running on {'☁️ Streamlit Cloud' if IS_CLOUD else '💻 Local'} | Data: `{DB_DIR}`")
