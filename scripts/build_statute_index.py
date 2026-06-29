#!/usr/bin/env python3
"""
Download and parse the full Chinese Criminal Law text from FAO/NPC public domain source.
Builds proper law_articles_full.jsonl with real article text.
Replaces the placeholder statute index with full content.

Usage:
    python scripts/build_statute_index.py --config config.yaml
"""
import re
import json
import os
import sys
import argparse
import pickle
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

def download_law_text():
    """Download full Criminal Law text from FAO public domain PDF."""
    import urllib.request
    url = "https://faolex.fao.org/docs/pdf/chn197566.pdf"
    pdf_path = "/tmp/criminal_law_china.pdf"
    
    print(f"[INFO] Downloading Criminal Law from {url}")
    urllib.request.urlretrieve(url, pdf_path)
    print(f"[INFO] Downloaded to {pdf_path}")
    return pdf_path

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF."""
    try:
        import pdfplumber
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
        return text
    except ImportError:
        pass
    
    try:
        import pypdf
        text = ""
        reader = pypdf.PdfReader(pdf_path)
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except ImportError:
        pass
    
    # Fallback: use pdftotext if available
    import subprocess
    result = subprocess.run(["pdftotext", pdf_path, "-"], capture_output=True, text=True)
    if result.returncode == 0:
        return result.stdout
    
    raise RuntimeError("No PDF extraction library available. Install: pip install pdfplumber")

def parse_articles(text):
    """
    Parse Criminal Law text into individual articles.
    Pattern: 第X条 【title】 content until next 第X条
    """
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Pattern to match article numbers in Chinese
    # Matches: 第一条, 第二十三条, 第三百四十八条 etc.
    article_pattern = re.compile(r'第([零一二三四五六七八九十百千]+)条\s*(?:【[^】]*】\s*)?')
    
    articles = []
    matches = list(article_pattern.finditer(text))
    
    cn_num_map = {
        '零':0,'一':1,'二':2,'三':3,'四':4,
        '五':5,'六':6,'七':7,'八':8,'九':9,
        '十':10,'百':100,'千':1000
    }
    
    def cn_to_int(cn):
        result, current = 0, 0
        for char in cn:
            if char in {'零','一','二','三','四','五','六','七','八','九'}:
                current = cn_num_map[char]
            elif char == '十':
                if current == 0:
                    current = 1
                result += current * 10
                current = 0
            elif char == '百':
                if current == 0:
                    current = 1
                result += current * 100
                current = 0
            elif char == '千':
                if current == 0:
                    current = 1
                result += current * 1000
                current = 0
        result += current
        return result
    
    for i, match in enumerate(matches):
        art_cn = match.group(1)
        try:
            art_num = cn_to_int(art_cn)
        except:
            continue
        
        # Extract content: from end of this match to start of next
        start = match.end()
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        content = text[start:end].strip()
        
        # Skip very short content (likely parsing errors)
        if len(content) < 10:
            continue
        
        article_id = f"刑法第{art_num}条"
        
        articles.append({
            "article_id": article_id,
            "law": "中华人民共和国刑法",
            "article_num": art_num,
            "article_cn": art_cn,
            "text": f"{article_id} {content}",
            "source": "statute"
        })
    
    return articles

def build_statute_jsonl(articles, output_path):
    """Save articles to jsonl."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        for art in articles:
            f.write(json.dumps(art, ensure_ascii=False) + '\n')
    print(f"[INFO] Saved {len(articles)} articles to {output_path}")

def rebuild_statute_indexes(articles, cfg):
    """Rebuild BM25 and FAISS statute indexes with real article text."""
    from parse_labels import tokenize_legal
    from rank_bm25 import BM25Okapi
    
    print(f"[INFO] Building BM25 statute index with {len(articles)} articles...")
    tokenized = [tokenize_legal(a["text"]) for a in articles]
    bm25 = BM25Okapi(tokenized, k1=1.6, b=0.5)
    
    bm25_path = os.path.join(REPO_ROOT, cfg["indexes"]["bm25_statutes"])
    # Backup existing
    if os.path.exists(bm25_path):
        import shutil
        shutil.move(bm25_path, bm25_path + ".BACKUP")
        print(f"[INFO] Backed up old index to {bm25_path}.BACKUP")
    
    with open(bm25_path, 'wb') as f:
        pickle.dump({"bm25": bm25, "chunks": articles}, f)
    print(f"[INFO] Saved BM25 statute index to {bm25_path}")
    
    # Save updated chunks file
    chunks_path = os.path.join(REPO_ROOT, cfg["data"]["chunks_statutes"])
    build_statute_jsonl(articles, chunks_path)
    
    # Save metadata for FAISS (same format)
    meta_path = os.path.join(REPO_ROOT, cfg["indexes"]["faiss_statutes_meta"])
    if os.path.exists(meta_path):
        import shutil
        shutil.move(meta_path, meta_path + ".BACKUP")
    with open(meta_path, 'w') as f:
        for art in articles:
            f.write(json.dumps(art, ensure_ascii=False) + '\n')
    print(f"[INFO] Updated FAISS metadata to {meta_path}")
    print(f"[IMPORTANT] FAISS statute index needs rebuilding:")
    print(f"  python scripts/embed_chunks_multi_gpu.py --config config.yaml --corpus statutes")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    parser.add_argument("--pdf", default=None,
                        help="Path to local PDF if already downloaded")
    args = parser.parse_args()
    
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    # Download or use local PDF
    if args.pdf and os.path.exists(args.pdf):
        pdf_path = args.pdf
        print(f"[INFO] Using local PDF: {pdf_path}")
    else:
        pdf_path = download_law_text()
    
    # Extract text
    print("[INFO] Extracting text from PDF...")
    text = extract_text_from_pdf(pdf_path)
    print(f"[INFO] Extracted {len(text)} characters")
    
    # Parse articles
    print("[INFO] Parsing articles...")
    articles = parse_articles(text)
    print(f"[INFO] Parsed {len(articles)} articles")
    
    # Show sample
    if articles:
        print("\n[SAMPLE] First 3 articles:")
        for a in articles[:3]:
            print(f"  {a['article_id']}: {a['text'][:100]}...")
        print(f"\n[SAMPLE] Key articles:")
        key_arts = [67, 72, 232, 234, 264, 348]
        for num in key_arts:
            found = [a for a in articles if a['article_num'] == num]
            if found:
                print(f"  {found[0]['article_id']}: {found[0]['text'][:120]}...")
    
    # Rebuild indexes
    rebuild_statute_indexes(articles, cfg)
    
    print("\n[DONE] Statute index rebuilt with full article text.")
    print("Now rebuild FAISS index:")
    print("  python scripts/embed_chunks_multi_gpu.py --config config.yaml --corpus statutes")

if __name__ == "__main__":
    main()
