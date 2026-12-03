"""
Imatinib Qualitative Pharmacokinetics Metadatabase - CSV to JSON Converter
- Read CSV files from local 'qualitative_information_metadatabase' folder (if present)
- Also accept user uploads (e.g., from GitHub: imatinib_pharmacokinetics_qualitative_knowledge.csv)
- All articles get unique UUIDs and are combined into a single JSON
- Supports deduplication by DOI, EID, or Scopus ID
- Custom folder path input via UI with os.path.join path handling
- Debug info for troubleshooting path issues
- FIXED: Proper NaN/Inf sanitization to ensure strict JSON compliance (null instead of NaN)
"""

import streamlit as st
import pandas as pd
import json
import uuid
import re
import os
import math
import numpy as np
from pathlib import Path
from datetime import datetime
from io import StringIO
from typing import Optional, List, Tuple, Dict, Any


def sanitize_for_json(obj: Any) -> Any:
    """
    Recursively replace NaN, Inf, -Inf, numpy NA, pandas NA/NaT with None.
    Ensures output is strictly JSON-compliant (no bare NaN literals).
    """
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, np.generic):
        # Catches numpy scalars: np.nan, np.int64, np.float32, etc.
        if np.issubdtype(type(obj), np.floating) or np.issubdtype(type(obj), np.complexfloating):
            val = float(obj)
            if math.isnan(val) or math.isinf(val):
                return None
            return val
        # For integer numpy types, convert to native Python
        return obj.item()
    else:
        # Catch pandas NA, NaT, and any other null-like singletons
        try:
            if pd.isna(obj) and obj is not None and not isinstance(obj, (str, bool, int, float)):
                return None
        except Exception:
            pass
        return obj


def parse_single_csv_section(section_content: str, source_filename: str, section_index: int) -> List[Dict[str, Any]]:
    """Parse one CSV section, return list of dicts with unique IDs."""
    try:
        # Read CSV with UTF-8 encoding, handle missing values, force string dtype to preserve leading zeros
        df = pd.read_csv(StringIO(section_content), encoding='utf-8', dtype=str, keep_default_na=False)

        # Replace empty/whitespace-only cells AND common missing-value strings with None
        df = df.replace(r'^\s*$', None, regex=True)
        df = df.replace(['NaN', 'nan', 'NAN', 'NA', 'N/A', 'null', 'NULL', 'None', 'none'], None)

        # Final pandas-level sweep: any remaining pandas/numpy NA → None
        df = df.where(df.notna(), None)

        records = df.to_dict(orient='records')

        # CRITICAL: sanitize so no float NaN survives into JSON
        records = [sanitize_for_json(record) for record in records]

        # Add tracking metadata to each record
        for record in records:
            record['unique_id'] = str(uuid.uuid4())
            record['source_file'] = source_filename
            record['section_index'] = section_index
            record['import_timestamp'] = datetime.now().isoformat()

        return records
    except pd.errors.EmptyDataError:
        st.warning(f"⚠️ Empty CSV section {section_index} in {source_filename}")
        return []
    except pd.errors.ParserError as e:
        st.warning(f"⚠️ CSV parse error in section {section_index} of {source_filename}: {e}")
        return []
    except UnicodeDecodeError as e:
        st.warning(f"⚠️ Encoding error in {source_filename}: {e}. Try saving as UTF-8.")
        return []
    except Exception as e:
        st.warning(f"⚠️ Failed to parse section {section_index} in {source_filename}: {type(e).__name__}: {e}")
        return []


def parse_multi_section_csv(file_content: str, source_filename: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Split file by blank lines, parse each chunk as CSV."""
    # Split by one or more blank lines (handles \n\n, \n \n, etc.)
    sections = re.split(r'\n\s*\n', file_content.strip())
    all_articles: List[Dict[str, Any]] = []
    sections_parsed = 0

    for i, section in enumerate(sections):
        section = section.strip()
        if not section:
            continue
        # Basic validation: must have comma and newline to be CSV
        if ',' in section and '\n' in section:
            articles = parse_single_csv_section(section, source_filename, i)
            if articles:
                all_articles.extend(articles)
                sections_parsed += 1
        else:
            st.warning(f"⚠️ Skipping section {i+1} in `{source_filename}` – not valid CSV format")

    summary = {
        "sections_parsed": sections_parsed,
        "total_articles": len(all_articles),
        "total_sections_found": len([s for s in sections if s.strip()])
    }
    return all_articles, summary


def parse_single_csv_file(file_content: str, source_filename: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Parse a CSV file (may be multi-section or single)."""
    file_content_stripped = file_content.strip()

    if re.search(r'\n\s*\n', file_content_stripped):
        st.info(f"📄 `{source_filename}`: multi-section format detected")
        return parse_multi_section_csv(file_content, source_filename)
    else:
        articles = parse_single_csv_section(file_content_stripped, source_filename, 0)
        summary = {
            "sections_parsed": 1 if articles else 0,
            "total_articles": len(articles),
            "total_sections_found": 1
        }
        return articles, summary


def get_csv_files_from_folder(folder_path: str) -> List[Path]:
    """Scan a folder for all .csv files using os.path.join for path construction."""
    normalized_path = os.path.normpath(folder_path)

    if not os.path.exists(normalized_path):
        return []
    if not os.path.isdir(normalized_path):
        st.warning(f"⚠️ Path '{folder_path}' exists but is not a directory")
        return []

    csv_files = []
    try:
        for filename in os.listdir(normalized_path):
            if filename.lower().endswith('.csv'):
                file_full_path = os.path.join(normalized_path, filename)
                if os.path.isfile(file_full_path):
                    csv_files.append(Path(file_full_path))
    except PermissionError:
        st.warning(f"⚠️ Permission denied reading folder: {normalized_path}")
        return []
    except Exception as e:
        st.warning(f"⚠️ Error scanning folder {normalized_path}: {e}")
        return []

    csv_files.sort(key=lambda p: p.name)

    if not csv_files:
        st.info(f"📁 Folder '{folder_path}' contains no .csv files")
    else:
        st.success(f"📁 Found {len(csv_files)} CSV file(s) in '{folder_path}'")

    return csv_files


def find_qualitative_metadatabase_folder() -> str:
    """
    Auto-detect the imatinib QUALITATIVE metadatabase folder by checking common paths.
    Uses os.path.join for all path operations.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Prioritize "qualitative" specific folder names to avoid quantitative data mix-ups
    candidates = [
        os.path.join(script_dir, "qualitative_information_metadatabase"),
        os.path.join(script_dir, "imatinib_qualitative_metadatabase"),
        os.path.join(script_dir, "qualitative_metadatabase"),
        os.path.join(script_dir, "metadatabase", "qualitative"),
        os.path.join(os.getcwd(), "qualitative_information_metadatabase"),
        os.path.join(os.getcwd(), "imatinib_qualitative_metadatabase"),
        os.path.join(os.getcwd(), "qualitative_metadatabase"),
        "qualitative_information_metadatabase",
        "qualitative_metadatabase",
    ]

    for path in candidates:
        normalized = os.path.normpath(path)
        if os.path.exists(normalized) and os.path.isdir(normalized):
            try:
                has_csv = any(f.lower().endswith('.csv') for f in os.listdir(normalized))
                if has_csv:
                    return path
            except Exception:
                pass
    
    return "qualitative_information_metadatabase"  # Default fallback


def process_file_from_path(file_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read a CSV file from disk and parse it."""
    filename = file_path.name
    file_str_path = str(file_path)

    try:
        content = None
        for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1']:
            try:
                with open(file_str_path, 'r', encoding=encoding) as f:
                    content = f.read()
                if encoding != 'utf-8':
                    st.info(f"ℹ️ `{filename}` read with fallback encoding: {encoding}")
                break
            except UnicodeDecodeError:
                continue

        if content is None:
            raise ValueError("Could not decode file with any supported encoding")

        articles, summary = parse_single_csv_file(content, filename)
        return articles, summary

    except Exception as e:
        st.error(f"❌ Error reading `{file_str_path}`: {type(e).__name__}: {e}")
        return [], {"error": f"{type(e).__name__}: {str(e)}"}


def process_uploaded_files(uploaded_files: List) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Process user-uploaded files."""
    all_articles: List[Dict[str, Any]] = []
    file_summaries: Dict[str, Any] = {}

    for uploaded_file in uploaded_files:
        try:
            file_bytes = uploaded_file.read()
            content = None

            try:
                content = file_bytes.decode('utf-8')
            except UnicodeDecodeError:
                for encoding in ['utf-8-sig', 'latin-1', 'cp1252']:
                    try:
                        content = file_bytes.decode(encoding)
                        st.info(f"ℹ️ `{uploaded_file.name}` decoded with fallback: {encoding}")
                        break
                    except UnicodeDecodeError:
                        continue

            if content is None:
                raise UnicodeDecodeError("utf-8", file_bytes[:100], 0, 100, "Could not decode")

            articles, summary = parse_single_csv_file(content, uploaded_file.name)
            all_articles.extend(articles)
            file_summaries[uploaded_file.name] = summary

            if articles:
                st.success(f"✅ Upload `{uploaded_file.name}` → {summary['total_articles']} articles")
            else:
                st.warning(f"⚠️ No articles found in upload `{uploaded_file.name}`")

        except Exception as e:
            st.error(f"❌ Error processing upload `{uploaded_file.name}`: {type(e).__name__}: {e}")
            file_summaries[uploaded_file.name] = {"error": f"{type(e).__name__}: {str(e)}"}

    return all_articles, file_summaries


def process_folder_files(folder_csv_paths: List[Path]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Process all CSV files from the local folder."""
    all_articles: List[Dict[str, Any]] = []
    file_summaries: Dict[str, Any] = {}

    for file_path in folder_csv_paths:
        articles, summary = process_file_from_path(file_path)
        all_articles.extend(articles)
        file_summaries[file_path.name] = summary

        if "error" in summary:
            st.error(f"❌ Folder file `{file_path.name}`: {summary['error']}")
        elif articles:
            st.success(f"✅ Folder `{file_path.name}` → {summary['total_articles']} articles")

    return all_articles, file_summaries


def deduplicate_articles(articles: List[Dict[str, Any]], key_field: str = 'DOI') -> Tuple[List[Dict[str, Any]], int]:
    """Remove duplicate articles based on a key field."""
    if not articles:
        return [], 0

    seen: set = set()
    unique: List[Dict[str, Any]] = []
    duplicates_removed = 0

    for article in articles:
        key = None
        # Prioritize Scopus-specific identifiers
        id_fields = [key_field, 'DOI', 'EID', 'Scopus ID', 'Article ID', 'unique_id']

        for field in id_fields:
            if field in article and article[field] and str(article[field]).strip():
                key = f"{field}:{str(article[field]).strip().lower()}"
                break

        if key is None:
            key = article.get('unique_id')

        if key and key not in seen:
            seen.add(key)
            unique.append(article)
        else:
            duplicates_removed += 1

    return unique, duplicates_removed


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def main():
    st.set_page_config(
        page_title="Imatinib Qualitative Metadatabase CSV to JSON",
        page_icon="💊",
        layout="wide",
        menu_items={
            'Get Help': 'https://github.com/anilkunwar/imatinib_pharmacokinetics2026',
            'Report a bug': 'https://github.com/anilkunwar/imatinib_pharmacokinetics2026/issues',
            'About': "### Imatinib Qualitative Pharmacokinetics Metadatabase Converter\n\nConvert Scopus export CSV files to a unified, strict JSON format with unique IDs."
        }
    )

    st.title("💊 Imatinib Qualitative Pharmacokinetics Metadatabase Converter")
    st.markdown(
        "**Convert Scopus export CSV files to unified JSON format for the Imatinib Qualitative Metadatabase**\n\n"
        "**Features:**\n"
        "- ✅ Auto-detect CSV files in `qualitative_information_metadatabase` folder\n"
        "- ✅ Upload additional CSV files (e.g., `imatinib_pharmacokinetics_qualitative_knowledge.csv`)\n"
        "- ✅ Handle multi-section CSV exports (separated by blank lines)\n"
        "- ✅ Assign unique UUID v4 to every article\n"
        "- ✅ Optional deduplication by DOI, EID, or Scopus ID\n"
        "- ✅ **FIXED**: Strict JSON compliance — all missing values output as `null` (no bare `NaN`)"
    )

    with st.sidebar:
        st.header("⚙️ Settings")

        st.subheader("📁 Source Folder")
        default_folder = find_qualitative_metadatabase_folder()

        folder_path_input = st.text_input(
            "CSV folder path (relative or absolute)",
            value=default_folder,
            help="Enter path to folder containing Imatinib Qualitative CSV exports. Auto-detected from common locations."
        )

        resolved_path = os.path.normpath(os.path.join(os.getcwd(), folder_path_input)) if not os.path.isabs(folder_path_input) else os.path.normpath(folder_path_input)
        st.caption(f"Resolved: `{resolved_path}`")

        st.subheader("🔁 Deduplication")
        enable_dedup = st.checkbox(
            "Remove duplicate articles",
            value=True,
            help="Check to remove articles with matching DOI, EID, or Scopus ID"
        )
        dedup_field = st.selectbox(
            "Primary key for deduplication",
            options=['DOI', 'EID', 'Scopus ID', 'Title'],
            index=0,
            disabled=not enable_dedup,
            help="Field to use as primary identifier when removing duplicates"
        )

        st.subheader("🔍 Debug")
        show_debug = st.checkbox("Show working directory info", value=False)

        if show_debug:
            st.markdown("**Path Diagnostics**")
            st.code(f"📍 os.getcwd(): {os.getcwd()}")
            st.code(f"📄 Script dir: {os.path.dirname(os.path.abspath(__file__))}")
            st.code(f"📁 Input path: {folder_path_input}")
            st.code(f"🔗 Resolved: {resolved_path}")
            st.code(f"✅ Exists: {os.path.exists(resolved_path)}")
            st.code(f"📂 Is dir: {os.path.isdir(resolved_path) if os.path.exists(resolved_path) else 'N/A'}")

            if os.path.exists(resolved_path) and os.path.isdir(resolved_path):
                try:
                    csv_files = [f for f in os.listdir(resolved_path) if f.lower().endswith('.csv')]
                    st.code(f"📄 CSV files: {len(csv_files)}")
                    for cf in csv_files[:5]:
                        fp = os.path.join(resolved_path, cf)
                        size = os.path.getsize(fp)
                        st.caption(f"  • {cf} ({format_file_size(size)})")
                except Exception as e:
                    st.code(f"⚠️ Error listing: {e}")

        st.header("📖 How to Use")
        st.markdown(
            "1. **Folder mode**: Place Scopus CSV exports in the `qualitative_information_metadatabase` folder\n"
            "2. **Upload mode**: Download from [GitHub](https://github.com/anilkunwar/imatinib_pharmacokinetics2026/blob/main/concept_graph/metadatabase/imatinib_pharmacokinetics_qualitative_knowledge.csv) and upload below\n"
            "3. **Convert**: Click the button to process all sources\n"
            "4. **Download**: Get your combined, strict-compliance JSON file"
        )

        if st.button("🔄 Refresh Folder Scan", use_container_width=True):
            st.rerun()

    st.divider()

    st.subheader("📁 Folder Source")
    folder_csv_paths = []
    folder_valid = False

    if folder_path_input:
        normalized_input = os.path.normpath(folder_path_input)
        check_path = normalized_input if os.path.isabs(normalized_input) else os.path.normpath(os.path.join(os.getcwd(), folder_path_input))

        if os.path.exists(check_path) and os.path.isdir(check_path):
            folder_valid = True
            folder_csv_paths = get_csv_files_from_folder(check_path)
        else:
            st.warning(f"⚠️ Folder not found: `{folder_path_input}`\n\nResolved path: `{check_path}`")

    if folder_csv_paths:
        with st.expander(f"View {len(folder_csv_paths)} CSV file(s) found", expanded=False):
            for fp in folder_csv_paths:
                try:
                    size = os.path.getsize(str(fp))
                    st.text(f"• {fp.name} ({format_file_size(size)})")
                except Exception:
                    st.text(f"• {fp.name}")

    st.subheader("📤 Upload Additional Files")
    uploaded_files = st.file_uploader(
        "Select CSV files to upload (multiple allowed)",
        type=['csv'],
        accept_multiple_files=True,
        help="Upload files like imatinib_pharmacokinetics_qualitative_knowledge.csv directly from your computer."
    )

    st.divider()
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        convert_btn = st.button("🚀 Convert to JSON", type="primary", use_container_width=True)

    if convert_btn:
        all_articles: List[Dict[str, Any]] = []
        file_summaries: Dict[str, Any] = {}

        total_sources = len(folder_csv_paths) + (len(uploaded_files) if uploaded_files else 0)
        if total_sources == 0:
            st.warning("⚠️ No source files found. Add files to the folder or upload CSV files to continue.")
            return

        progress_bar = st.progress(0)
        processed_count = 0

        if folder_csv_paths and folder_valid:
            st.info(f"🔄 Processing {len(folder_csv_paths)} file(s) from folder...")
            folder_articles, folder_summaries = process_folder_files(folder_csv_paths)
            all_articles.extend(folder_articles)
            file_summaries.update(folder_summaries)
            processed_count += len(folder_csv_paths)
            progress_bar.progress(processed_count / max(total_sources, 1))

        if uploaded_files:
            st.info(f"🔄 Processing {len(uploaded_files)} uploaded file(s)...")
            upload_articles, upload_summaries = process_uploaded_files(uploaded_files)
            all_articles.extend(upload_articles)
            file_summaries.update(upload_summaries)
            processed_count += len(uploaded_files)
            progress_bar.progress(1.0)

        progress_bar.empty()

        if enable_dedup and all_articles:
            original_count = len(all_articles)
            all_articles, removed_count = deduplicate_articles(all_articles, key_field=dedup_field)
            if removed_count > 0:
                st.info(f"🔁 Deduplication: Removed {removed_count} duplicate(s), {len(all_articles)} unique article(s) remaining")
            else:
                st.success(f"🔁 No duplicates found based on '{dedup_field}'")

        if not all_articles:
            st.error("❌ No articles found in any source files. Please check CSV formatting and encoding.")
            return

        total_articles = len(all_articles)
        total_files_with_data = sum(1 for s in file_summaries.values() if s.get("total_articles", 0) > 0)
        
        st.success(f"✅ **Success!** Processed **{total_articles:,} article(s)** from **{total_files_with_data} file(s)**")

        summary_data = []
        for fname, summary in file_summaries.items():
            summary_data.append({
                "File": fname,
                "Articles": summary.get("total_articles", 0),
                "Status": "❌ Error" if "error" in summary else "✅ OK"
            })

        if summary_data:
            st.subheader("📊 Processing Summary")
            st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

        with st.expander("🔍 Preview: First 3 Articles", expanded=False):
            for i, article in enumerate(all_articles[:3], 1):
                title = article.get('Title') or article.get('title') or 'N/A'
                authors = article.get('Authors') or article.get('Author full names') or 'N/A'
                year = article.get('Year') or 'N/A'
                uid = article.get('unique_id', 'N/A')

                st.markdown(f"**{i}.** `{uid[:8]}...`")
                st.markdown(f"📝 **{str(title)[:120]}{'...' if len(str(title)) > 120 else ''}**")
                st.caption(f"👥 {str(authors)[:80]}... | 📅 {year}")
                st.divider()

        st.subheader("💾 Download Combined JSON")
        
        # STRICT JSON COMPLIANCE: allow_nan=False ensures no NaN literals slip through
        combined_json = json.dumps(all_articles, indent=2, ensure_ascii=False, allow_nan=False)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        combined_filename = f"imatinib_qualitative_metadatabase_combined_{timestamp}.json"

        json_size_kb = len(combined_json.encode('utf-8')) / 1024
        st.download_button(
            label=f"⬇️ Download JSON ({total_articles:,} articles, {json_size_kb:.1f} KB)",
            data=combined_json,
            file_name=combined_filename,
            mime="application/json",
            use_container_width=True
        )

        with st.expander("🔧 Advanced Export Options"):
            col_a, col_b = st.columns(2)
            with col_a:
                minified_json = json.dumps(all_articles, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                st.download_button(
                    label="⬇️ Download Minified JSON",
                    data=minified_json,
                    file_name=f"imatinib_qualitative_metadatabase_minified_{timestamp}.json",
                    mime="application/json",
                    use_container_width=True
                )
            with col_b:
                id_df = pd.DataFrame([
                    {'unique_id': a['unique_id'], 'doi': a.get('DOI', 'N/A'), 'title': a.get('Title') or a.get('title') or 'N/A'} 
                    for a in all_articles
                ])
                st.download_button(
                    label="⬇️ Download IDs & DOIs (CSV)",
                    data=id_df.to_csv(index=False),
                    file_name=f"imatinib_qualitative_ids_{timestamp}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

    st.divider()
    st.caption(
        f"Imatinib Qualitative Pharmacokinetics Metadatabase Converter • "
        f"Session: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} • "
        f"Working dir: {os.getcwd()} • "
        "Strict JSON compliance enforced (NaN → null)"
    )


if __name__ == "__main__":
    main()
