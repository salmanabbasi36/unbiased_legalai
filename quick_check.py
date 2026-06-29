#!/usr/bin/env python3
"""Quick System Health Check"""
import sys
from pathlib import Path

def quick_check():
    print("🏥 Quick System Health Check")
    print("=" * 50)
    
    issues = []
    
    # 1. Python version
    if sys.version_info < (3, 8):
        issues.append(f"Python {sys.version_info.major}.{sys.version_info.minor} < 3.8")
    else:
        print("✅ Python version OK")
    
    # 2. Check critical files
    if Path("scripts/preprocess_cail.py").exists():
        print("✅ Scripts found")
    else:
        issues.append("Missing scripts")
    
    # 3. Check data
    if Path("data/processed/embeddings/law_chunk_index.faiss").exists():
        print("✅ FAISS index found")
    else:
        issues.append("FAISS index missing")
    
    # 4. Check packages
    try:
        import torch
        import transformers
        print("✅ Key packages installed")
    except ImportError as e:
        issues.append(f"Missing package")
    
    # Summary
    print("\n" + "=" * 50)
    if issues:
        print("❌ Issues found:")
        for issue in issues:
            print(f"  - {issue}")
        return 1
    else:
        print("✅ System healthy!")
        return 0

if __name__ == "__main__":
    sys.exit(quick_check())
