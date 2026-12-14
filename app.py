# -*- coding: utf-8 -*-
# ==============================================================================
# 総合探究研究システム
# 研究テーマ: 「ローカル環境（GPU+Ollama）による株式取引判断および実用性の検証」
#
# 【3エンジン独立自動売買システム】
# ・⚙️ Pythonプログラム（固定ルールベース）
# ・🖥️ Ollama（ローカルGPU LLM: ニュース文章を読んで自然言語推論）
# ・☁️ クラウドAI（Gemini / OpenAI: 同じRAGコンテキストを使用）
#
# 【透明性について】
# Pythonは完全決定論的（同じ入力 → 必ず同じ答え）
# OllamaとクラウドAIはLLMのため確率的（同じ入力でも毎回微妙に変わる）
# 全エンジンが同じDBニュースをRAGコンテキストとして受け取る
# ==============================================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import sqlite3
import html
import io
import json
import os
import re
import uuid
import zipfile
import math
import time
import random
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

# ==============================================================================
# 0. 環境変数 (.env) 安全読み込み & 共通シークレット保護ヘルパー
# ==============================================================================
GEMINI_DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
]
_GEMINI_EXCLUDED_KEYWORDS = ("image", "tts", "embedding", "audio", "veo", "imagen", "robotics")


def _sanitize_api_key(value: str) -> str:
    """APIキー文字列から空白・改行・全角スペース・BOM等を除去する"""
    return re.sub(r'[\s\r\n\t\u200b\u3000\ufeff]+', '', value or '')


def _mask_secret_in_text(text: str, secret: str = "") -> str:
    """エラーメッセージ等にAPIキーやクエリパラメータが含まれても露出しないようマスクする"""
    masked = str(text or "")
    if secret:
        masked = masked.replace(secret, "[REDACTED]")
    masked = re.sub(r'([?&]key=)[^&\s\'"]+', r'\1[REDACTED]', masked)
    return masked


def load_local_env(env_path: str | None = None) -> dict[str, str]:
    """
    同ディレクトリの .env ファイルを標準ライブラリのみで安全に読み込み、
    未設定の環境変数のみ os.environ に反映する（OS環境変数を優先）。
    """
    target = env_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    loaded: dict[str, str] = {}
    if not os.path.isfile(target):
        return loaded

    try:
        with open(target, "r", encoding="utf-8-sig") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                if not re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', key):
                    continue
                val = v.strip()
                if len(val) >= 2 and val[0] in ('"', "'"):
                    quote_char = val[0]
                    end_idx = val.find(quote_char, 1)
                    if end_idx != -1:
                        val = val[1:end_idx]
                else:
                    val = re.sub(r'\s+#.*$', '', val).strip()
                loaded[key] = val
                os.environ.setdefault(key, val)
    except OSError:
        pass
    return loaded


def _get_env_api_key(provider: str, env_path: str | None = None) -> tuple[str, str]:
    """
    .env および OS 環境変数から対象プロバイダのAPIキーを安全に取得する。
    戻り値: (サニタイズ済みAPIキー, 取得元ラベル 'env_file' | 'os_env' | '')
    """
    env_file_vars = load_local_env(env_path)
    if "Gemini" in provider:
        candidates = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    elif "OpenAI" in provider:
        candidates = ("OPENAI_API_KEY",)
    else:
        candidates = ()

    for var_name in candidates:
        raw_val = os.environ.get(var_name, "")
        cleaned = _sanitize_api_key(raw_val)
        if cleaned:
            source = "env_file" if var_name in env_file_vars and _sanitize_api_key(env_file_vars[var_name]) == cleaned else "os_env"
            return cleaned, source
    return "", ""


load_local_env()

# ==============================================================================
# 1. ページ設定 & スタイル
# ==============================================================================
st.set_page_config(
    page_title="3エンジン比較 自動取引研究システム",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-title  { font-size: 1.8rem; font-weight: 700; margin-bottom: 0.15rem; }
    .sub-title   { font-size: 0.88rem; opacity: 0.7; margin-bottom: 1rem; }
    .engine-card { border-radius:10px; padding:1rem 1.2rem; margin-bottom:0.8rem; }
    .eng-python  { background-color:rgba(245,158,11,0.08); border:1px solid rgba(245,158,11,0.3); }
    .eng-ollama  { background-color:rgba(16,185,129,0.08); border:1px solid rgba(16,185,129,0.3); }
    .eng-cloud   { background-color:rgba(59,130,246,0.08); border:1px solid rgba(59,130,246,0.3); }
    .badge-buy   { display:inline-flex; padding:.2rem .75rem; background:rgba(16,185,129,.15); color:#10B981; font-weight:700; border-radius:6px; font-size:.9rem; border:1px solid rgba(16,185,129,.35); }
    .badge-sell  { display:inline-flex; padding:.2rem .75rem; background:rgba(239,68,68,.15);  color:#EF4444; font-weight:700; border-radius:6px; font-size:.9rem; border:1px solid rgba(239,68,68,.35); }
    .badge-hold  { display:inline-flex; padding:.2rem .75rem; background:rgba(245,158,11,.15); color:#F59E0B; font-weight:700; border-radius:6px; font-size:.9rem; border:1px solid rgba(245,158,11,.35); }
    .rule-box    { background:rgba(59,130,246,.07); border:1px solid rgba(59,130,246,.25); border-radius:8px; padding:.9rem 1.1rem; margin-bottom:.9rem; font-size:.88rem; line-height:1.65; }
    .research-box{ background:rgba(139,92,246,.07); border:1px solid rgba(139,92,246,.3); border-radius:8px; padding:.9rem 1.1rem; margin-bottom:.9rem; font-size:.87rem; line-height:1.65; }
    .rag-card    { background:rgba(128,128,128,.07); border-left:3px solid #3B82F6; padding:.6rem .9rem; border-radius:0 6px 6px 0; margin-bottom:.5rem; font-size:.85rem; }
    .rag-meta    { opacity:.72; font-size:.76rem; display:flex; justify-content:space-between; margin-bottom:.2rem; }
    .vscore      { background:rgba(59,130,246,.2); color:#60A5FA; padding:2px 5px; border-radius:4px; font-weight:600; font-size:.74rem; }
    .longterm-box{ background:rgba(16,185,129,.07); border:1px solid rgba(16,185,129,.25); border-radius:6px; padding:.65rem .9rem; margin-bottom:.7rem; font-size:.86rem; }
    .pilot-box   { background:rgba(59,130,246,.07); border-left:4px solid #3B82F6; border-radius:6px; padding:.7rem 1rem; margin-bottom:.9rem; }
    .prompt-box  { background:rgba(0,0,0,.15); border:1px solid rgba(128,128,128,.3); border-radius:6px; padding:.7rem 1rem; font-family:monospace; font-size:.78rem; white-space:pre-wrap; word-break:break-all; max-height:300px; overflow-y:auto; }
    .diff-python { color:#F59E0B; font-weight:600; }
    .diff-llm    { color:#10B981; font-weight:600; }
    .dup-warn    { background:rgba(239,68,68,.08); border:1px solid rgba(239,68,68,.3); border-radius:6px; padding:.6rem .9rem; font-size:.85rem; margin-bottom:.6rem; }
    .timing-note { font-size:.8rem; opacity:.7; background:rgba(128,128,128,.06); border-radius:6px; padding:.5rem .8rem; margin-bottom:.7rem; }
    div[data-testid="stMetric"] { background:rgba(128,128,128,.04); border-radius:8px; padding:.4rem .7rem; border:1px solid rgba(128,128,128,.12); }
</style>
""", unsafe_allow_html=True)

DB_PATH = "stock_research.db"

DEFAULT_WATCHLIST_RAW = (
    "7203.T, 6758.T, 9984.T, 8035.T, 8306.T, 7974.T, 6861.T, 4063.T, "
    "9433.T, 6501.T, 7267.T, 6752.T, 4661.T, 8058.T, 7832.T, "
    "6702.T, 9432.T, 4519.T, 2914.T, 6723.T, "
    "AAPL, NVDA, MSFT, TSLA, AMD, AMZN, GOOG, META, INTC, CRM, "
    "NFLX, JPM, V, JNJ, PLTR"
)

# ==============================================================================
# 2. SQLite DB 初期化
# ==============================================================================
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db(); c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS news (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL,
        title TEXT UNIQUE NOT NULL, content TEXT NOT NULL,
        source TEXT DEFAULT 'MANUAL', url TEXT DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);""")
    for eng in ("python", "ollama", "cloud"):
        c.execute(f"""CREATE TABLE IF NOT EXISTS portfolio_cash_{eng} (
            id INTEGER PRIMARY KEY, balance REAL NOT NULL);""")
        c.execute(f"SELECT COUNT(*) AS n FROM portfolio_cash_{eng};")
        if c.fetchone()["n"] == 0:
            c.execute(f"INSERT INTO portfolio_cash_{eng} (id, balance) VALUES (1, 1000000.0);")
        c.execute(f"""CREATE TABLE IF NOT EXISTS portfolio_positions_{eng} (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT UNIQUE NOT NULL,
            shares INTEGER NOT NULL, avg_price REAL NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);""")
        c.execute(f"""CREATE TABLE IF NOT EXISTS trade_history_{eng} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            ticker TEXT NOT NULL, action TEXT NOT NULL,
            shares INTEGER NOT NULL, price REAL NOT NULL,
            total_amount REAL NOT NULL, reason TEXT NOT NULL);""")
    c.execute("""CREATE TABLE IF NOT EXISTS backtest_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_key TEXT UNIQUE NOT NULL,
        status TEXT NOT NULL DEFAULT 'running',
        strategy_label TEXT NOT NULL,
        mode_label TEXT NOT NULL,
        period_days INTEGER NOT NULL,
        initial_cap REAL NOT NULL,
        ollama_model TEXT DEFAULT '',
        cloud_provider TEXT DEFAULT '',
        cloud_model TEXT DEFAULT '',
        target_tickers TEXT NOT NULL,
        completed_tickers TEXT NOT NULL DEFAULT '[]',
        results_json TEXT NOT NULL DEFAULT '{}',
        export_json_path TEXT DEFAULT '',
        error_message TEXT DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);""")
    c.execute("""CREATE TABLE IF NOT EXISTS backtest_trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id INTEGER NOT NULL,
        ticker TEXT NOT NULL,
        engine TEXT NOT NULL,
        record_type TEXT NOT NULL DEFAULT 'TRADE',
        trade_date TEXT NOT NULL,
        action TEXT NOT NULL,
        shares INTEGER NOT NULL DEFAULT 0,
        price REAL NOT NULL DEFAULT 0.0,
        buy_date TEXT DEFAULT '',
        sell_date TEXT DEFAULT '',
        buy_price REAL DEFAULT 0.0,
        sell_price REAL DEFAULT 0.0,
        pnl REAL DEFAULT 0.0,
        pnl_pct REAL DEFAULT 0.0,
        is_stop_loss INTEGER DEFAULT 0,
        buy_reason TEXT DEFAULT '',
        sell_reason TEXT DEFAULT '',
        reason TEXT DEFAULT '',
        rag_news_json TEXT DEFAULT '[]',
        rag_news_summary TEXT DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);""")
    conn.commit(); conn.close()

init_db()

# ==============================================================================
# 3. ニュース重複削除 & クリーニング
#
# 【設計】
# ① 高速モード(O(n)): タイトルの先頭30文字正規化 → 一致するものを削除
# ② 精密モード(O(n×ticker_size)): 同一銘柄内でJaccard類似度で重複検出
#    Jaccard(A,B) = |A∩B| / |A∪B| (単語集合の重なり率)
#    threshold: 0.65 → 65%以上の単語が被っていたら重複とみなす
# ==============================================================================
def _title_tokens(title: str) -> frozenset:
    """タイトルから2文字以上の単語を抽出してfrozensetで返す"""
    return frozenset(w.lower() for w in re.findall(r'[\w\u3040-\u30ff\u4e00-\u9faf]{2,}', title))

def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b: return 0.0
    return len(a & b) / len(a | b)

def deduplicate_news_fast() -> tuple[int, int]:
    """
    高速重複削除（O(n)）: タイトルの正規化先頭30文字でグルーピング
    同じグループ内では最もcontentが長いものを残し、他を削除する
    Returns: (before_count, deleted_count)
    """
    conn = get_db(); c = conn.cursor()
    rows = c.execute("SELECT id, title, content FROM news ORDER BY id ASC;").fetchall()
    before = len(rows)

    # 正規化: 記号・空白除去 → 先頭40文字をキーにグルーピング
    groups: dict[str, list] = {}
    for r in rows:
        key = re.sub(r'[^\w\u3040-\u30ff\u4e00-\u9faf]', '', r["title"].lower())[:40]
        if key not in groups: groups[key] = []
        groups[key].append({"id": r["id"], "content_len": len(r["content"] or "")})

    to_delete = []
    for key, items in groups.items():
        if len(items) <= 1: continue
        # contentが最長のものを残す
        best = max(items, key=lambda x: x["content_len"])
        for item in items:
            if item["id"] != best["id"]: to_delete.append(item["id"])

    if to_delete:
        c.execute(f"DELETE FROM news WHERE id IN ({','.join('?'*len(to_delete))});", to_delete)
        conn.commit()
    conn.close()
    # キャッシュリセット
    for k in ("all_news_docs",): 
        if k in st.session_state: del st.session_state[k]
    return before, len(to_delete)

def deduplicate_news_precise(threshold: float = 0.65) -> tuple[int, int]:
    """
    精密重複削除（Jaccard類似度）: 同一ticker内でペアワイズ比較
    threshold=0.65 → 単語の65%以上が被っていたら重複
    ※ticker内件数が多いと時間がかかるため、GLOBALは先頭500件のみ対象
    Returns: (before_count, deleted_count)
    """
    conn = get_db(); c = conn.cursor()
    rows = c.execute("SELECT id, ticker, title, content FROM news ORDER BY id ASC;").fetchall()
    before = len(rows)

    # ticker別にグルーピング
    by_ticker: dict[str, list] = {}
    for r in rows:
        key = r["ticker"]
        if key not in by_ticker: by_ticker[key] = []
        by_ticker[key].append({"id": r["id"], "title": r["title"], "content_len": len(r["content"] or "")})

    to_delete = set()
    for ticker, items in by_ticker.items():
        # GLOBALは最新500件のみチェック（パフォーマンス保護）
        check_items = items[-500:] if ticker == "GLOBAL" else items
        tokens_list = [(_title_tokens(item["title"]), item) for item in check_items]
        for i in range(len(tokens_list)):
            if tokens_list[i][1]["id"] in to_delete: continue
            for j in range(i + 1, len(tokens_list)):
                if tokens_list[j][1]["id"] in to_delete: continue
                sim = _jaccard(tokens_list[i][0], tokens_list[j][0])
                if sim >= threshold:
                    # content_lenが短い方を削除（情報量が少ない方）
                    shorter = tokens_list[i][1] if tokens_list[i][1]["content_len"] < tokens_list[j][1]["content_len"] else tokens_list[j][1]
                    to_delete.add(shorter["id"])

    if to_delete:
        c.execute(f"DELETE FROM news WHERE id IN ({','.join('?'*len(to_delete))});", list(to_delete))
        conn.commit()
    conn.close()
    for k in ("all_news_docs",):
        if k in st.session_state: del st.session_state[k]
    return before, len(to_delete)

def get_news_stats() -> dict:
    """DB内のニュース統計情報（重複候補の件数など）"""
    conn = get_db(); c = conn.cursor()
    total = c.execute("SELECT COUNT(*) FROM news;").fetchone()[0]
    by_ticker = c.execute("SELECT ticker, COUNT(*) AS cnt FROM news GROUP BY ticker ORDER BY cnt DESC LIMIT 10;").fetchall()
    # 正規化キーで重複候補を検出（高速）
    rows = c.execute("SELECT title FROM news;").fetchall()
    conn.close()
    seen = {}; dup_candidates = 0
    for r in rows:
        key = re.sub(r'[^\w\u3040-\u30ff\u4e00-\u9faf]', '', r["title"].lower())[:40]
        if key in seen: dup_candidates += 1
        else: seen[key] = 1
    return {"total": total, "dup_candidates": dup_candidates, "by_ticker": list(by_ticker)}

# ==============================================================================
# 4. ベクトル検索 (DB全件 TF-IDF × Cosine Similarity)
# ==============================================================================
def tokenize_text(text: str):
    words = re.findall(r'[\w\u3040-\u30ff\u4e00-\u9faf]+', text.lower())
    clean = text.replace(" ", "").lower()
    ngrams = [clean[i:i+2] for i in range(len(clean) - 1)]
    return list(set(words + ngrams))

def build_vector_index_all():
    conn = get_db()
    rows = conn.cursor().execute(
        "SELECT id, ticker, title, content, source, created_at FROM news ORDER BY id DESC;"
    ).fetchall()
    conn.close()
    return [{"id": r["id"], "ticker": r["ticker"], "title": r["title"],
             "content": r["content"], "source": r["source"],
             "created_at": str(r["created_at"])[:16]} for r in rows]

def get_all_docs_cached():
    if "all_news_docs" not in st.session_state:
        with st.spinner("📊 DB全件ベクトルインデックス構築中..."):
            st.session_state.all_news_docs = build_vector_index_all()
    return st.session_state.all_news_docs

def compute_vector_similarity(query_text: str, documents: list, top_k: int = 6):
    if not documents: return []
    q_tok = tokenize_text(query_text)
    d_toks = [tokenize_text(d["title"] + " " + d["content"]) for d in documents]
    all_w = set(q_tok)
    for dt in d_toks: all_w.update(dt)
    vocab = list(all_w); vidx = {w: i for i, w in enumerate(vocab)}
    N = len(documents) + 1
    df_cnt = {}
    for dt in d_toks + [q_tok]:
        for w in set(dt): df_cnt[w] = df_cnt.get(w, 0) + 1
    idf = {w: math.log((N + 1) / (df_cnt.get(w, 0) + 1)) + 1.0 for w in vocab}
    def vec(toks):
        v = [0.0] * len(vocab)
        for w in toks:
            if w in vidx: v[vidx[w]] += 1.0
        for i, w in enumerate(vocab): v[i] *= idf[w]
        n = math.sqrt(sum(x*x for x in v))
        return [x/n for x in v] if n > 0 else v
    qv = vec(q_tok); qtk = query_text.split()[0].upper()
    scored = []
    for i, doc in enumerate(documents):
        dv = vec(d_toks[i])
        sim = sum(a*b for a, b in zip(qv, dv))
        if doc["ticker"].upper() == qtk: sim += 0.25
        elif doc["ticker"].upper() == "GLOBAL": sim += 0.08
        scored.append({**doc, "vscore": round(max(0.0, min(1.0, sim)) * 100.0, 1)})
    scored.sort(key=lambda x: x["vscore"], reverse=True)
    return scored[:top_k]

def get_longterm_sentiment(ticker: str, all_docs: list):
    pos_w = ["好調","成長","拡大","最高益","増益","需要","AI","改善","上振れ","新製品","上昇","高値","黒字","投資","強気"]
    neg_w = ["懸念","利上げ","減益","下方修正","リコール","インフレ","下落","コスト増","赤字","減収","安値","規制","弱気"]
    tk = ticker.strip().upper()
    rel = [d for d in all_docs if d["ticker"] == tk or d["ticker"] == "GLOBAL"]
    total = len(rel)
    if total == 0: return "DBに関連ニュースなし。", 50.0, 0
    pos = sum(1 for r in rel if any(w in r["title"] + r["content"] for w in pos_w))
    neg = sum(1 for r in rel if any(w in r["title"] + r["content"] for w in neg_w))
    score = max(10.0, min(90.0, 50.0 + ((pos - neg) / max(1, total)) * 40.0))
    label = "強気・成長基調" if score >= 58 else "弱気・警戒感" if score <= 42 else "中立・拮抗"
    summary = f"DB全件集計({total}件) 好材料:{pos}件/懸念:{neg}件 → 長期スコア:{score:.1f}点({label})"
    return summary, score, total

def get_rag_context(ticker: str, all_docs: list, top_k: int = 6):
    lt_sum, lt_score, total = get_longterm_sentiment(ticker, all_docs)
    q = f"{ticker.strip().upper()} 株価 業績 決算 市場 成長 利上げ 円安"
    top = compute_vector_similarity(q, all_docs, top_k=top_k)
    lines = [lt_sum, f"\n【ベクトル検索 Top{top_k}件（DB全{len(all_docs)}件から）】"]
    for d in top:
        lines.append(f"・【{d['ticker']}】(類似度:{d['vscore']}%) {d['title']} ({d['source']})\n  {d['content']}")
    return "\n".join(lines), top, lt_sum, lt_score

def get_rag_context_ollama(ticker: str, all_docs: list, top_k: int = 4):
    """
    Ollama用: 個別企業の一次IR・適時開示・事業発表を最優先抽出するRAGコンテキスト
    【対象情報源】: PR TIMES (公式IR), 個別銘柄ニュース, yfinance (企業開示)
    """
    tk = ticker.strip().upper()
    pr_and_ticker_docs = [d for d in all_docs if d["ticker"] == tk or "PR TIMES" in d.get("source", "") or "yfinance" in d.get("source", "")]
    target_pool = pr_and_ticker_docs if len(pr_and_ticker_docs) >= 3 else all_docs
    q = f"{tk} 決算 業績 新製品 提携 IR 開示 増益 事業"
    top = compute_vector_similarity(q, target_pool, top_k=top_k)
    lines = [f"【Ollama特化: 企業IR・個別材料RAG (対象: {tk})】"]
    for d in top:
        lines.append(f"・[{d['source']}] {d['title']}\n  {d['content']}")
    if not top:
        lines.append("※現在、個別企業に関する一次IR・適時開示ニュースはDBに未登録です。")
    return "\n".join(lines), top

def get_rag_context_cloud(ticker: str, all_docs: list, top_k: int = 4):
    """
    クラウドAI用: NHK経済、マクロ経済、為替、金利、世界情勢を最優先抽出するRAGコンテキスト
    【対象情報源】: NHK経済, Yahoo!ニュース(ビジネス), GoogleNews(日米市場・経済)
    """
    macro_docs = [d for d in all_docs if d["ticker"] == "GLOBAL" or "NHK" in d.get("source", "") or "Yahoo" in d.get("source", "")]
    target_pool = macro_docs if len(macro_docs) >= 3 else all_docs
    q = "日米 金融政策 為替 円安 金利 インフレ 景況感 世界市況 経済"
    top = compute_vector_similarity(q, target_pool, top_k=top_k)
    lines = [f"【クラウドAI特化: マクロ経済・世界情勢RAG (関連銘柄: {ticker.strip().upper()})】"]
    for d in top:
        lines.append(f"・[{d['source']}] {d['title']}\n  {d['content']}")
    if not top:
        lines.append("※現在、マクロ経済に関するニュースはDBに未登録です。")
    return "\n".join(lines), top

# ==============================================================================
# 5. 取引ルール表（透明性）
#
# 【Pythonプログラムの特性（純化版）】
# ・純粋なテクニカル計算専門（RSI、SMA20、移動平均乖離率の数値閾値のみ）
# ・ニュースDB・ベクトル検索・自然言語は一切見ない（完全決定論的対照群）
# ・同じ株価・RSI・SMAを入力すれば100%完全に同じ判断を出力（再現性保証）
#
# 【Ollamaの特性（企業分析・ミクロアナリスト）】
# ・個別企業の一次IR・適時開示（PR TIMES等）や企業固有ニュースを優先分析
# ・足元の事業カタリスト、新製品、業務提携、業績インパクトを深く読む
#
# 【クラウドAIの特性（大局マクロ・トップダウン戦略家）】
# ・NHK・Yahoo!等のマクロ経済指標、為替（円安/円高）、金利、世界情勢を優先分析
# ・市場全体の地合いや大局観が対象銘柄に与える波及効果を評価
# ==============================================================================
PYTHON_RULES = {
    "ハイブリッド": {
        "description": "純粋テクニカル総合（モメンタム × トレンドフォロー・ニュース完全不使用）",
        "buy_conditions": [
            "RSI(14) 38〜55（過熱せず適正な押し目圏内）",
            "現在値 > SMA20（20日移動平均より上方・上昇トレンド）",
            "SMA乖離率 ≥ +0.5%（勢いのある上昇モメンタム）",
        ],
        "sell_conditions": [
            "RSI(14) > 68（買われすぎ・過熱圏での機械的利確）",
            "現在値 < SMA20（移動平均を割り込み・下落トレンド転換）",
        ],
        "blend": "純テクニカル計算: RSI健全度(50%) + SMAトレンド(50%) → 65点以上でBUY",
    },
    "短期スイング": {
        "description": "テクニカル指標の歪み（急激な売られすぎ自律反発）を捉えるオシレーター特化戦略",
        "buy_conditions": [
            "RSI(14) < 35（強い売られすぎ → 反発期待）",
            "スコア計算: RSI<32で+35点、RSI<38で+20点、株価>SMA20で+10点",
        ],
        "sell_conditions": [
            "RSI(14) > 68（過熱 → 利確）",
            "取得値から -5% 下落（緊急ロスカットルール）",
        ],
        "blend": "テクニカルスコア ≥ 65点でBUY（ニュース・ファンダは一切不参照）",
    },
    "中長期バリュー": {
        "description": "安定した移動平均トレンドフォロー（長期上昇基調の追従・ニュース完全不使用）",
        "buy_conditions": [
            "現在値 > SMA20 × 1.01（SMAから1%以上の明確な上昇トレンド）",
            "RSI(14) 42〜60（堅調かつ過熱感のない巡航速度）",
        ],
        "sell_conditions": [
            "現在値 < SMA20 × 0.96（移動平均から4%以上の下落で明確なトレンド割れ）",
        ],
        "blend": "移動平均線乖離度とRSI安定性による純粋な数値計算式のみ",
    },
}

def get_llm_prompt(ticker: str, price: float, sma20: float, rsi: float, rag_context: str, strategy: str, engine_type: str = "ollama") -> str:
    """
    LLMへ送信するXAI対応プロンプト（Chain of Thought形式）
    エンジンごとの個性（Ollama: 企業分析型 / クラウド: 大局マクロ型）に応じたペルソナを設定。
    """
    sma_diff_pct = ((price - sma20) / sma20 * 100.0) if sma20 > 0 else 0.0

    if engine_type == "cloud":
        role_desc = "【グローバルマクロ・トップダウン戦略アナリスト】"
        perspective = (
            "あなたは大局的な世界情勢・日米金融政策・為替・金利・市場全体の地合いを鳥瞰する専門家です。\n"
            "個別の細部よりも、マクロ環境の追い風・向かい風がこの銘柄にどう波及するかを最重視して判断してください。"
        )
        step2_desc = "マクロ経済・為替・金利・世界情勢から読み取った市場の地合いトップ2〜3点を50字以内"
        step3_desc = "マクロ経済や市場環境に起因する主なリスク要因を30字以内"
    else:
        role_desc = "【個別企業分析・ミクロアナリスト】"
        perspective = (
            "あなたは企業の足元の公式IR発表・適時開示・業績カタリスト・新製品・提携を精査する専門家です。\n"
            "マクロ情勢よりも、対象企業の事業進捗と一次開示情報の強さを最重視して判断してください。"
        )
        step2_desc = "企業IR・適時開示・事業ニュースから読み取った材料トップ2〜3点を50字以内"
        step3_desc = "対象企業の事業展開や足元の業績に関する主なリスク要因を30字以内"

    return f"""=== 投資判断依頼（XAI: 段階的推論形式） ===
銘柄: 【{ticker}】 / 戦略: 【{strategy}】
あなたの役割: {role_desc}
{perspective}

--- テクニカル指標（グラフから自動算出）---
現在値: {price:,.1f}円 / SMA20: {sma20:,.1f}円
RSI(14): {rsi:.1f}  [70超=過熱, 30未満=売られすぎ反発圏, 40-60=中立]
SMA乖離: {sma_diff_pct:+.1f}%  [プラス=SMA上方=上昇傾向, マイナス=下落傾向]

--- DBから取得した特化RAGニュース（自然言語テキスト）---
{rag_context}

=== 出力指示（必ず4ステップで推論してからJSONのみ返答）===
{{"step1_technical": "テクニカル指標のみを見た評価: RSIとSMAから何が読み取れるか50字以内",
  "step2_news": "{step2_desc}",
  "step3_risk": "{step3_desc}",
  "step4_synthesis": "ステップ1〜3を統合してこの判断に至った理由を60字以内",
  "action": "BUY"または"SELL"または"HOLD",
  "confidence": 0.0から1.0の確信度,
  "reason": "判断全体の要約を80字以内",
  "tech_score": 0から100のテクニカル評価,
  "fund_score": 0から100のファンダメンタルズ評価}}"""

# ==============================================================================
# 6. ニューススクレイピング
# ==============================================================================
def scrape_market_news(target_tickers: list, max_items: int = 5):
    """
    多角的な複数ニュースソースからの同時収集 & 重複排除
    ソース一覧:
    1. 📰 Yahoo!ニュース (経済ビジネス速報: ロイター・時事通信・東洋経済・FISCO等)
    2. 🏛️ NHK 経済ニュース (金融政策・為替・市況の客観報道)
    3. 📢 PR TIMES (上場企業IR・新製品・業務提携の公式一次リリース)
    4. 🌐 Google News (国内・海外マクロおよび個別銘柄)
    5. 🇺🇸 yfinance (米国株・グローバル市場速報)
    """
    conn = get_db(); c = conn.cursor(); saved = 0
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}

    # 既存タイトルの正規化セットを取得（事前重複チェック用）
    existing_titles = set()
    for row in c.execute("SELECT title FROM news ORDER BY id DESC LIMIT 500;").fetchall():
        clean_t = re.sub(r'^[【\[\(].*?[】\]\)]\s*', '', row["title"]).strip().lower()
        if clean_t:
            existing_titles.add(clean_t[:35])

    def _try_insert(ticker, title, content, source, url):
        nonlocal saved
        t = title.strip()
        if not t or len(t) < 5: return False
        # タイトル正規化（【速報】や(写真)などの媒体別プレフィックスを除去）
        norm = re.sub(r'^[【\[\(].*?[】\]\)]\s*', '', t).strip().lower()[:35]
        if norm in existing_titles:
            return False  # 重複排除
        clean_url = url.split("?utm_")[0].split("&utm_")[0]
        try:
            c.execute("INSERT OR IGNORE INTO news (ticker,title,content,source,url) VALUES (?,?,?,?,?);",
                      (ticker, t, content[:300] or t, source, clean_url))
            if c.rowcount > 0:
                existing_titles.add(norm)
                saved += 1
                return True
        except Exception:
            pass
        return False

    def _xml_text(elem, tag_name: str) -> str:
        child = elem.find(tag_name)
        return (child.text or "").strip() if child is not None and child.text else ""

    source_results = {}

    # ── 1. Yahoo!ニュース ビジネス経済（ロイター・時事・FISCO等の統合） ──
    try:
        y_url = "https://news.yahoo.co.jp/rss/topics/business.xml"
        res = requests.get(y_url, headers=headers, timeout=4)
        if res.status_code == 200:
            root = ET.fromstring(res.content)
            cnt_src = 0
            for item in root.findall("./channel/item")[:8]:
                t = _xml_text(item, "title")
                d = re.sub(r"<[^>]+>", "", _xml_text(item, "description")).strip()
                l = _xml_text(item, "link")
                if _try_insert("GLOBAL", t, d, "Yahoo!ニュース", l):
                    cnt_src += 1
            source_results["Yahoo!ニュース"] = f"OK (+{cnt_src})"
        else:
            source_results["Yahoo!ニュース"] = f"HTTP {res.status_code}"
    except Exception as e:
        source_results["Yahoo!ニュース"] = f"失敗 ({type(e).__name__})"

    # ── 2. NHK 経済ニュース（為替・金利・政策・産業動向の公的情報） ──
    try:
        nhk_url = "https://www3.nhk.or.jp/rss/news/cat5.xml"
        res = requests.get(nhk_url, headers=headers, timeout=4)
        if res.status_code == 200:
            root = ET.fromstring(res.content)
            cnt_src = 0
            for item in root.findall("./channel/item")[:8]:
                t = _xml_text(item, "title")
                d = re.sub(r"<[^>]+>", "", _xml_text(item, "description")).strip()
                l = _xml_text(item, "link")
                if _try_insert("GLOBAL", t, d, "NHK経済", l):
                    cnt_src += 1
            source_results["NHK経済"] = f"OK (+{cnt_src})"
        else:
            source_results["NHK経済"] = f"HTTP {res.status_code}"
    except Exception as e:
        source_results["NHK経済"] = f"失敗 ({type(e).__name__})"

    # ── 3. PR TIMES（企業公式IR・新製品・提携の一次情報） ──
    try:
        pr_url = "https://prtimes.jp/index.rdf"
        res = requests.get(pr_url, headers=headers, timeout=4)
        if res.status_code == 200:
            root = ET.fromstring(res.content)
            items = root.findall(".//{http://purl.org/rss/1.0/}item") or root.findall("./channel/item")
            cnt_src = 0
            for item in items[:8]:
                t = ""; d = ""; l = ""
                for child in item:
                    if child.tag.endswith("title"): t = (child.text or "").strip()
                    elif child.tag.endswith("description"): d = re.sub(r"<[^>]+>", "", (child.text or "")).strip()
                    elif child.tag.endswith("link"): l = (child.text or "").strip()
                if t and _try_insert("GLOBAL", t, d, "PR TIMES(公式IR)", l):
                    cnt_src += 1
            source_results["PR TIMES"] = f"OK (+{cnt_src})"
        else:
            source_results["PR TIMES"] = f"HTTP {res.status_code}"
    except Exception as e:
        source_results["PR TIMES"] = f"失敗 ({type(e).__name__})"

    # ── 4. Google News (マクロ日本経済 & 米国市況) ──
    gn_fail = 0
    gn_cnt = 0
    for tk_tag, g_url in [
        ("GLOBAL", "https://news.google.com/rss/search?q=%E6%A0%AA%E5%BC%8F+%E6%97%A5%E6%9C%AC%E7%B5%8C%E6%B8%88&hl=ja&gl=JP&ceid=JP:ja"),
        ("GLOBAL", "https://news.google.com/rss/search?q=stock+market+fed+economy&hl=en&gl=US&ceid=US:en"),
    ]:
        try:
            res = requests.get(g_url, headers=headers, timeout=4)
            if res.status_code == 200:
                root = ET.fromstring(res.content)
                for item in root.findall("./channel/item")[:6]:
                    t = _xml_text(item, "title")
                    d = re.sub(r"<[^>]+>", "", _xml_text(item, "description")).strip()
                    l = _xml_text(item, "link")
                    if _try_insert(tk_tag, t, d, "GoogleNews", l):
                        gn_cnt += 1
            else:
                gn_fail += 1
        except Exception:
            gn_fail += 1
    source_results["GoogleNews(マクロ)"] = f"OK (+{gn_cnt})" if gn_fail == 0 else f"一部失敗 ({gn_fail}件)"

    # ── 5. 個別銘柄別ニュース（Google News ＋ yfinance） ──
    tk_fail = 0
    tk_cnt = 0
    for ticker in target_tickers[:12]:
        tk = ticker.strip().upper()
        kw = tk.replace(".T", " 株式 業績")
        try:
            enc = urllib.parse.quote(kw)
            r = requests.get(f"https://news.google.com/rss/search?q={enc}&hl=ja&gl=JP&ceid=JP:ja", headers=headers, timeout=4)
            if r.status_code == 200:
                root = ET.fromstring(r.content)
                for item in root.findall("./channel/item")[:max_items]:
                    t = _xml_text(item, "title")
                    d = re.sub(r"<[^>]+>", "", _xml_text(item, "description")).strip()
                    l = _xml_text(item, "link")
                    if _try_insert(tk, t, d, "GoogleNews", l):
                        tk_cnt += 1
        except Exception:
            tk_fail += 1

        # yfinance (米国株の海外レポート・英語ニュース)
        try:
            for n in (yf.Ticker(tk).news or [])[:3]:
                ttl = (n.get("title") or "").strip()
                pub = n.get("publisher", "yfinance")
                lnk = n.get("link", "")
                if ttl and _try_insert(tk, ttl, f"{pub}: {ttl}", f"yfinance({pub})", lnk):
                    tk_cnt += 1
        except Exception:
            pass
    source_results["個別銘柄ニュース"] = f"OK (+{tk_cnt})" if tk_fail == 0 else f"+{tk_cnt} (取得失敗 {tk_fail}銘柄)"

    conn.commit(); conn.close()
    if "all_news_docs" in st.session_state: del st.session_state["all_news_docs"]
    st.session_state["last_scrape_summary"] = {"saved": saved, "sources": source_results}
    return saved

# ==============================================================================
# 7. 株価データ取得
# ==============================================================================
@st.cache_data(ttl=180)
def fetch_stock_data(ticker: str, days: int = 90):
    try:
        buf = int(days * 1.6) + 40
        end = datetime.now(); start = end - timedelta(days=buf)
        df = yf.download(ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), progress=False, timeout=10)
        if df.empty or len(df) < 15: return None, f"'{ticker}' データ取得失敗"
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df["SMA20"] = df["Close"].rolling(20).mean()
        delta = df["Close"].diff()
        gain = delta.clip(lower=0); loss = -delta.clip(upper=0)
        ag = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        al = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        df["RSI"] = 100.0 - (100.0 / (1.0 + ag / (al + 1e-9)))
        return df.tail(days).copy(), None
    except Exception as e: return None, str(e)

# ==============================================================================
# 8. 推論エンジン 3種
# ==============================================================================
def get_ollama_models():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200: return [m.get("name") for m in r.json().get("models", [])]
    except Exception: pass
    return []

def _parse_llm_json(raw_text: str) -> dict | None:
    """LLMの応答文字列からJSONオブジェクトを安全に抽出・パースする"""
    if not raw_text or not str(raw_text).strip():
        return None
    cleaned = re.sub(r"```(?:json)?", "", str(raw_text)).strip().rstrip("`").strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def _safe_int_score(val, default: int = 50) -> int:
    """0〜100のスコア値を文字列混入時でも安全に整数化する"""
    try:
        num = float(val)
    except (TypeError, ValueError):
        m = re.search(r"-?\d+(?:\.\d+)?", str(val or ""))
        num = float(m.group(0)) if m else float(default)
    return max(0, min(100, int(round(num))))


def _safe_confidence(val, default: float = 0.5) -> float:
    """確信度を0.0〜1.0の範囲に安全に正規化する"""
    try:
        conf = float(val)
    except (TypeError, ValueError):
        m = re.search(r"-?\d+(?:\.\d+)?", str(val or ""))
        conf = float(m.group(0)) if m else float(default)
    if conf > 1.0:
        conf /= 100.0
    return max(0.0, min(1.0, conf))


def _normalize_xai_result(data: dict, prefix: str = "") -> dict:
    """Ollama・クラウドAI共通のXAI推論結果正規化ヘルパー"""
    action = str(data.get("action", "HOLD")).strip().upper()
    if action not in ("BUY", "SELL", "HOLD"):
        action = "HOLD"
    raw_reason = str(data.get("reason") or "根拠なし").strip()
    reason = f"[{prefix}] {raw_reason}" if prefix else raw_reason
    return {
        "status": "ok",
        "action": action,
        "confidence": _safe_confidence(data.get("confidence", 0.5)),
        "reason": reason,
        "tech_score": _safe_int_score(data.get("tech_score", 50)),
        "fund_score": _safe_int_score(data.get("fund_score", 50)),
        "step1_technical": str(data.get("step1_technical") or "（取得できませんでした）"),
        "step2_news":      str(data.get("step2_news")      or "（取得できませんでした）"),
        "step3_risk":      str(data.get("step3_risk")      or "（取得できませんでした）"),
        "step4_synthesis": str(data.get("step4_synthesis") or "（取得できませんでした）"),
    }


def query_ollama(model: str, ticker: str, price: float, sma20: float, rsi: float,
                 rag_context: str, strategy: str, timeout: int = 30):
    """
    Ollama LLM inference with XAI 4-step chain-of-thought reasoning.
    Role: Micro / Corporate IR Analyst (企業分析型エージェント)
    step1: technical / step2: corporate IR / step3: company risk / step4: synthesis
    """
    prompt = get_llm_prompt(ticker, price, sma20, rsi, rag_context, strategy, engine_type="ollama")
    st.session_state["last_llm_prompt"] = prompt
    try:
        r = requests.post("http://localhost:11434/api/generate",
                          json={"model": model, "prompt": prompt, "stream": False,
                                "format": "json", "options": {"temperature": 0.2}},
                          timeout=timeout)
        if r.status_code == 200:
            raw = r.json().get("response", "")
            st.session_state["last_ollama_raw"] = raw
            data = _parse_llm_json(raw)
            if data is None:
                return {"status": "err", "message": f"Ollama応答のJSON解析に失敗しました（モデル: {model}）"}
            return _normalize_xai_result(data)
        return {"status": "err", "message": f"Ollama HTTP {r.status_code}"}
    except requests.exceptions.ConnectionError:
        return {"status": "err", "message": "Ollama未起動。`ollama serve` を実行してください。"}
    except requests.exceptions.Timeout:
        return {"status": "err", "message": f"Ollamaタイムアウト（{timeout}秒超過 / モデル: {model}）"}
    except Exception as e:
        return {"status": "err", "message": str(e)}

def query_python(price: float, sma20: float, rsi: float, lt_score: float = 50.0, strategy: str = "ハイブリッド"):
    """
    Python rule-based decision engine. Fully deterministic (same input -> same output).
    Pure technical computation only (RSI, SMA20, diff).
    Zero news dependency (ニュースDB・ベクトル検索を一切参照しない純粋テクニカル対照群).
    """
    sma_diff = ((price - sma20) / sma20) * 100.0 if sma20 > 0 else 0.0
    sma_dir = "SMA上方(上昇傾向)" if price > sma20 else "SMA下方(下落傾向)"

    if strategy == "短期スイング":
        score = 50.0
        rsi_note = ""
        if rsi < 32:   score += 35; rsi_note = "RSI<32 → 強い売られすぎ → +35点"
        elif rsi < 38: score += 20; rsi_note = "RSI<38 → 売られすぎ気味 → +20点"
        elif rsi > 68: score -= 30; rsi_note = "RSI>68 → 過熱圏 → -30点"
        elif rsi > 58: score -= 15; rsi_note = "RSI>58 → やや過熱 → -15点"
        else:          rsi_note = f"RSI={rsi:.1f} → 中立域 → ±0点"
        sma_pts = 10 if price > sma20 else -10
        score += sma_pts
        action = "BUY" if score >= 65 else "SELL" if score <= 40 else "HOLD"
        threshold_note = f"スコア{score:.0f}点 ≥ 65点 → BUY" if action == "BUY" else f"スコア{score:.0f}点 ≤ 40点 → SELL" if action == "SELL" else f"スコア{score:.0f}点（40〜65の間） → HOLD"
        return {
            "status": "ok", "action": action, "confidence": 0.85 if action != "HOLD" else 0.50,
            "reason": f"[固定ルール/短期スイング] RSI={rsi:.1f} SMA乖離={sma_diff:+.1f}% → {action}",
            "tech_score": int(max(0, min(100, score))), "fund_score": 50,
            "step1_technical": f"RSI(14)={rsi:.1f}: {rsi_note}",
            "step2_news": "【純化】ニュースDB・テキストは一切参照していません（純粋なチャート・計算式専門対照群）。",
            "step3_risk": f"SMA乖離={sma_diff:+.1f}% ({sma_dir}) → 移動平均点数: {sma_pts:+.0f}点",
            "step4_synthesis": f"純テクニカル計算スコア={score:.0f}点 / {threshold_note}"
        }

    elif strategy == "中長期バリュー":
        score = 50.0
        if price > sma20 * 1.01 and 42 <= rsi <= 60:
            score += 25
            desc = "SMA20上抜け+1%かつRSI巡航速度(42-60) → 上昇トレンド確認 +25点"
        elif price < sma20 * 0.96:
            score -= 30
            desc = "SMA20から-4%以上の下落トレンド割れ → -30点"
        elif price > sma20:
            score += 10
            desc = "SMA20上方維持 → +10点"
        else:
            score -= 10
            desc = "SMA20下方推移 → -10点"
        action = "BUY" if score >= 65 else "SELL" if score <= 40 else "HOLD"
        threshold_note = f"スコア{score:.0f}点 ≥ 65点 → BUY" if action == "BUY" else f"スコア{score:.0f}点 ≤ 40点 → SELL" if action == "SELL" else f"スコア{score:.0f}点（40〜65の間） → HOLD"
        return {
            "status": "ok", "action": action, "confidence": 0.80 if action != "HOLD" else 0.50,
            "reason": f"[固定ルール/トレンド追従] SMA乖離={sma_diff:+.1f}% RSI={rsi:.1f} → {action}",
            "tech_score": int(max(0, min(100, score))), "fund_score": 50,
            "step1_technical": f"SMA20乖離={sma_diff:+.1f}% / RSI(14)={rsi:.1f}",
            "step2_news": "【純化】ニュースDB・テキストは一切参照していません（純粋なチャート・計算式専門対照群）。",
            "step3_risk": f"トレンド評価: {desc}",
            "step4_synthesis": f"純テクニカル計算スコア={score:.0f}点 / {threshold_note}"
        }

    else:  # ハイブリッド
        score = 50.0
        rsi_pts = 0
        if 38 <= rsi <= 55:
            rsi_pts = 20; rsi_desc = "RSI 38〜55 (押し目圏) → +20点"
        elif rsi < 35:
            rsi_pts = 15; rsi_desc = "RSI < 35 (売られすぎ) → +15点"
        elif rsi > 68:
            rsi_pts = -25; rsi_desc = "RSI > 68 (買われすぎ過熱) → -25点"
        else:
            rsi_pts = 0; rsi_desc = f"RSI={rsi:.1f} (中立) → ±0点"

        sma_pts = 15 if (price > sma20 and sma_diff >= 0.5) else (-15 if price < sma20 else 0)
        sma_desc = f"SMA乖離={sma_diff:+.1f}% ({'+15点' if sma_pts > 0 else '-15点' if sma_pts < 0 else '±0点'})"

        score += (rsi_pts + sma_pts)
        action = "BUY" if score >= 65 else "SELL" if score <= 40 else "HOLD"
        threshold_note = f"合計{score:.0f}点 ≥ 65点 → BUY" if action == "BUY" else f"合計{score:.0f}点 ≤ 40点 → SELL" if action == "SELL" else f"合計{score:.0f}点（40〜65の間） → HOLD"
        return {
            "status": "ok", "action": action, "confidence": 0.82 if action != "HOLD" else 0.50,
            "reason": f"[固定ルール/純テクニカル] RSI={rsi:.1f} SMA乖離={sma_diff:+.1f}% → {action}",
            "tech_score": int(max(0, min(100, score))), "fund_score": 50,
            "step1_technical": f"RSI評価: {rsi_desc}",
            "step2_news": "【純化】ニュースDB・テキストは一切参照していません（純粋なチャート・計算式専門対照群）。",
            "step3_risk": f"トレンド評価: {sma_desc}",
            "step4_synthesis": f"純テクニカル合計スコア={score:.0f}点 (基準50 + RSI{rsi_pts:+d} + SMA{sma_pts:+d}) / {threshold_note}"
        }

def get_gemini_models(api_key: str = "") -> list[str]:
    """Google AI Studioから無料枠で安定利用可能な現行GeminiモデルID一覧を動的取得 & 厳選"""
    clean_key = _sanitize_api_key(api_key)
    if not clean_key:
        return list(GEMINI_DEFAULT_MODELS) + ["✏️ 直接手動入力..."]

    url = "https://generativelanguage.googleapis.com/v1beta/models"
    headers = {"x-goog-api-key": clean_key}
    try:
        r = requests.get(url, headers=headers, timeout=5)
        if r.status_code == 200:
            data = r.json()
            found = []
            for m in data.get("models", []):
                name = m.get("name", "").replace("models/", "")
                lower_name = name.lower()
                methods = m.get("supportedGenerationMethods", [])
                if (
                    "generateContent" in methods
                    and "gemini" in lower_name
                    and not any(ex in lower_name for ex in _GEMINI_EXCLUDED_KEYWORDS)
                ):
                    found.append(name)
            if found:
                # 推奨モデルのうち実際にAPIで有効なものだけを先頭に配置し、残りを後ろへ追加
                merged = [m for m in GEMINI_DEFAULT_MODELS if m in found]
                for m in found:
                    if m not in merged:
                        merged.append(m)
                merged.append("✏️ 直接手動入力...")
                return merged
    except Exception:
        pass
    return list(GEMINI_DEFAULT_MODELS) + ["✏️ 直接手動入力..."]

def query_cloud(provider: str, api_key: str, ticker: str, price: float, sma20: float,
                rsi: float, rag_context: str, strategy: str, model: str = ""):
    """
    Cloud AI inference (Gemini / OpenAI).
    Role: Global Macro / Top-Down Strategist (大局マクロ型エージェント)
    step1: technical / step2: macro economy & forex / step3: systemic risk / step4: synthesis
    """
    clean_key = _sanitize_api_key(api_key)
    if not clean_key:
        clean_key, _ = _get_env_api_key(provider)

    if not clean_key:
        return {"status": "err", "message": "APIキーが入力されていません。.env ファイルまたはサイドバーで設定してください。"}

    prompt = get_llm_prompt(ticker, price, sma20, rsi, rag_context, strategy, engine_type="cloud")

    # ── Google Gemini API (選択モデルを100%直接送信 + 429 Quota Exceeded 指数バックオフ自動リトライ) ──
    if provider == "Google Gemini API":
        # UIで選択されたモデル名を100%そのまま使用。ハードコードなし、フォールバックなし。
        if not model or not str(model).strip():
            return {"status": "err", "message": "Geminiモデルが選択されていません。サイドバーのモデル選択ドロップダウンで選んでください。"}
        cur_model = str(model).replace("models/", "").strip()

        # URLクエリにはキーを載せず x-goog-api-key ヘッダーのみで送信してログ・例外への露出を防止
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{cur_model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": clean_key
        }
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json"
            }
        }

        # 429 Quota Exceeded / レート制限に対する安全なエクスポネンシャルバックオフリトライ
        max_retries = 3
        base_delay = 2.0
        last_error_msg = ""

        for attempt in range(max_retries + 1):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=25)
                if r.status_code == 200:
                    resp_json = r.json()
                    cand = resp_json.get("candidates", [])
                    if cand and "content" in cand[0] and "parts" in cand[0]["content"]:
                        raw_text = cand[0]["content"]["parts"][0].get("text", "")
                        d = _parse_llm_json(raw_text)
                        if d is None:
                            return {"status": "err", "message": f"Gemini応答のJSON解析に失敗しました ({cur_model})"}
                        return _normalize_xai_result(d, f"Gemini ({cur_model})")
                    else:
                        return {"status": "err", "message": f"Gemini返答構造異常: {_mask_secret_in_text(resp_json, clean_key)}"}

                # 429 (Quota Exceeded / Rate Limit) または 503 / 500 (一時的サーバー過負荷)
                if r.status_code in (429, 503, 500) and attempt < max_retries:
                    retry_after = r.headers.get("Retry-After")
                    try:
                        wait_sec = float(retry_after) if retry_after else (base_delay * (2 ** attempt) + random.uniform(0.3, 1.2))
                    except Exception:
                        wait_sec = base_delay * (2 ** attempt) + random.uniform(0.3, 1.2)
                    wait_sec = min(wait_sec, 15.0)
                    time.sleep(wait_sec)
                    continue

                err_detail = ""
                try:
                    err_detail = r.json().get("error", {}).get("message", r.text)
                except Exception:
                    err_detail = r.text[:200]
                err_detail = _mask_secret_in_text(err_detail, clean_key)
                last_error_msg = f"Gemini APIエラー ({cur_model} / HTTP {r.status_code}): {err_detail}"
                if r.status_code == 429 and ("free_tier" in err_detail.lower() or "quota" in err_detail.lower()):
                    last_error_msg += "\n\n💡【即時解決策】Google AI Studio 無料枠のレート制限 (RPM/RPD) に達しました。少し待って再実行するか、軽量・高スループットな【gemini-3.5-flash-lite】をお試しください（上限は Google AI Studio の Rate Limit 画面で確認できます）。"
                break

            except requests.exceptions.RequestException as e:
                if attempt < max_retries:
                    wait_sec = base_delay * (2 ** attempt) + random.uniform(0.3, 1.2)
                    time.sleep(wait_sec)
                    continue
                last_error_msg = f"Gemini通信エラー ({cur_model}): {_mask_secret_in_text(str(e), clean_key)}"
                break
            except Exception as e:
                last_error_msg = f"Gemini予期せぬエラー ({cur_model}): {_mask_secret_in_text(str(e), clean_key)}"
                break

        return {"status": "err", "message": last_error_msg}

    # ── OpenAI API (429 Quota Exceeded 指数バックオフ自動リトライ付き) ──
    elif provider == "OpenAI API":
        target_model = model.strip() if model.strip() else "gpt-4o-mini"
        headers = {
            "Authorization": f"Bearer {clean_key}",
            "Content-Type": "application/json"
        }
        body = {
            "model": target_model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"}
        }

        max_retries = 3
        base_delay = 2.0
        last_error_msg = ""

        for attempt in range(max_retries + 1):
            try:
                r = requests.post("https://api.openai.com/v1/chat/completions",
                                  headers=headers, json=body, timeout=25)
                if r.status_code == 200:
                    raw_text = r.json()["choices"][0]["message"]["content"]
                    d = _parse_llm_json(raw_text)
                    if d is None:
                        return {"status": "err", "message": f"OpenAI応答のJSON解析に失敗しました ({target_model})"}
                    return _normalize_xai_result(d, f"OpenAI ({target_model})")

                if r.status_code in (429, 503, 500) and attempt < max_retries:
                    retry_after = r.headers.get("Retry-After")
                    try:
                        wait_sec = float(retry_after) if retry_after else (base_delay * (2 ** attempt) + random.uniform(0.3, 1.2))
                    except Exception:
                        wait_sec = base_delay * (2 ** attempt) + random.uniform(0.3, 1.2)
                    wait_sec = min(wait_sec, 15.0)
                    time.sleep(wait_sec)
                    continue

                err_detail = r.text[:200]
                try:
                    err_detail = r.json().get("error", {}).get("message", r.text)
                except Exception: pass
                last_error_msg = f"OpenAI APIエラー ({target_model} / HTTP {r.status_code}): {_mask_secret_in_text(err_detail, clean_key)}"
                break

            except requests.exceptions.RequestException as e:
                if attempt < max_retries:
                    wait_sec = base_delay * (2 ** attempt) + random.uniform(0.3, 1.2)
                    time.sleep(wait_sec)
                    continue
                last_error_msg = f"OpenAI通信エラー ({target_model}): {_mask_secret_in_text(str(e), clean_key)}"
                break
            except Exception as e:
                last_error_msg = f"OpenAI予期せぬエラー ({target_model}): {_mask_secret_in_text(str(e), clean_key)}"
                break

        return {"status": "err", "message": last_error_msg}

    return {"status": "err", "message": "未対応のプロバイダです"}

# ==============================================================================
# 9. スクリーニング
# ==============================================================================
def scan_stocks_python(watchlist: list, strategy: str, all_docs: list = None):
    results = []
    for ticker in watchlist:
        tk = ticker.strip().upper()
        if not tk: continue
        df, err = fetch_stock_data(tk, days=30)
        if df is None or len(df) < 5: continue
        latest = df.iloc[-1]; prev = df.iloc[-2]
        price = float(latest["Close"]); prev_p = float(prev["Close"])
        chg = ((price - prev_p) / prev_p) * 100.0
        sma20 = float(latest["SMA20"]) if pd.notna(latest["SMA20"]) else price
        rsi = float(latest["RSI"]) if pd.notna(latest["RSI"]) else 50.0
        sma_diff = ((price - sma20) / sma20) * 100.0
        # Python純化: ニュースDB/ベクトル検索/lt_scoreを一切参照しない純粋テクニカル計算
        res = query_python(price, sma20, rsi, strategy=strategy)
        results.append({
            "ticker": tk, "market": "日本株" if ".T" in tk else "米国株",
            "price": price, "chg_pct": chg, "rsi": rsi, "sma_diff": sma_diff,
            "py_action": res["action"],
            "py_score": res["tech_score"],
            "py_reason": res["reason"]
        })
    df_r = pd.DataFrame(results)
    if not df_r.empty: df_r.sort_values("py_score", ascending=False, inplace=True)
    return df_r

# ==============================================================================
# 10. ポートフォリオ管理 & リスク管理（緊急ロスカット）
# ==============================================================================
def get_portfolio_status(eng: str):
    conn = get_db(); c = conn.cursor()
    c.execute(f"SELECT balance FROM portfolio_cash_{eng} WHERE id=1;")
    cash = c.fetchone()["balance"]
    c.execute(f"SELECT ticker, shares, avg_price FROM portfolio_positions_{eng} WHERE shares>0;")
    positions = c.fetchall()
    conn.close()
    pos_list = []; total_mkt = 0.0
    for p in positions:
        tk, sh, avg = p["ticker"], p["shares"], p["avg_price"]
        df, _ = fetch_stock_data(tk, days=5)
        cur = float(df.iloc[-1]["Close"]) if df is not None and not df.empty else avg
        mkt = cur * sh; pl = (cur - avg) * sh; total_mkt += mkt
        pos_list.append({"ticker":tk,"shares":sh,"avg_price":avg,"cur_price":cur,
                         "market_val":mkt,"pl_val":pl,"pl_pct":((cur-avg)/avg)*100.0 if avg>0 else 0.0})
    return cash, pos_list, cash + total_mkt

def execute_trade_for_engine(eng: str, ticker: str, action: str, price: float, reason: str, max_alloc: float = 300000.0):
    conn = get_db(); c = conn.cursor()
    c.execute(f"SELECT balance FROM portfolio_cash_{eng} WHERE id=1;")
    cash = c.fetchone()["balance"]
    c.execute(f"SELECT shares, avg_price FROM portfolio_positions_{eng} WHERE ticker=?;", (ticker,))
    pos = c.fetchone(); log = None
    eng_u = eng.upper()
    if action == "SELL" and pos and pos["shares"] > 0:
        sh = pos["shares"]; total = sh * price; cash += total
        c.execute(f"DELETE FROM portfolio_positions_{eng} WHERE ticker=?;", (ticker,))
        c.execute(f"INSERT INTO trade_history_{eng} (ticker,action,shares,price,total_amount,reason) VALUES (?,?,?,?,?,?);",
                  (ticker,"SELL",sh,price,total,reason))
        ico_sell = "🔴"
        log = f"{ico_sell} SELL {ticker} {sh}株 @{price:,.1f} (計{total:,.0f}円) [{eng_u}]"
    elif action == "BUY" and (pos is None or pos["shares"] == 0):
        alloc = min(max_alloc, cash * 0.8)
        if alloc >= price:
            sh = int(alloc // price); cost = sh * price; cash -= cost
            c.execute(f"INSERT OR REPLACE INTO portfolio_positions_{eng} (ticker,shares,avg_price) VALUES (?,?,?);", (ticker, sh, price))
            c.execute(f"INSERT INTO trade_history_{eng} (ticker,action,shares,price,total_amount,reason) VALUES (?,?,?,?,?,?);",
                  (ticker,"BUY",sh,price,cost,reason))
            ico_buy = "🟢"
            log = f"{ico_buy} BUY {ticker} {sh}株 @{price:,.1f} (計{cost:,.0f}円) [{eng_u}]"
    c.execute(f"UPDATE portfolio_cash_{eng} SET balance=? WHERE id=1;", (cash,))
    conn.commit(); conn.close()
    return log

def check_emergency_stop_loss(eng: str, current_prices: dict = None) -> list[str]:
    """
    保有中ポジションの緊急ロスカット判定 (-5.0% 強制損切り)
    買値 avg_price から -5.0% を割り込んだ場合、理由に関わらず即座に強制売却する。
    """
    conn = get_db(); c = conn.cursor()
    c.execute(f"SELECT ticker, shares, avg_price FROM portfolio_positions_{eng} WHERE shares>0;")
    positions = c.fetchall()
    conn.close()

    logs = []
    for p in positions:
        tk, sh, avg = p["ticker"], p["shares"], p["avg_price"]
        cur = None
        if current_prices and tk in current_prices:
            cur = current_prices[tk]
        else:
            df, _ = fetch_stock_data(tk, days=5)
            if df is not None and not df.empty:
                cur = float(df.iloc[-1]["Close"])
        if cur is None or avg <= 0: continue
        loss_pct = ((cur - avg) / avg) * 100.0
        if loss_pct <= -5.0:
            log = execute_trade_for_engine(
                eng, tk, "SELL", cur,
                reason=f"[緊急ロスカット -5%強制損切り] 買値{avg:,.1f}円から{loss_pct:.1f}%下落"
            )
            if log: logs.append(log)
    return logs

def _build_portfolio_equity_history(
    df_t: pd.DataFrame, current_equity: float, initial_capital: float = 1000000.0
) -> list[dict]:
    """
    約定履歴から総資産推移を算出する共通ヘルパー。
    保有中の他銘柄まで直近売買銘柄の単価で上書き評価しないよう、銘柄ごとの最終約定価格を保持する。
    """
    if df_t.empty:
        return [{"time": "初期", "equity": initial_capital}, {"time": "現在(時価)", "equity": current_equity}]

    running_cash = initial_capital
    holding_shares: dict[str, int] = {}
    last_price_by_ticker: dict[str, float] = {}
    rows_eq = [{"time": str(df_t.iloc[0]["timestamp"])[:16], "equity": initial_capital}]

    for _, row in df_t.iterrows():
        tk = str(row["ticker"])
        act = str(row["action"]).upper()
        sh = int(row["shares"])
        amt = float(row["total_amount"])
        pr = float(row["price"])
        last_price_by_ticker[tk] = pr

        if act == "BUY":
            running_cash -= amt
            holding_shares[tk] = holding_shares.get(tk, 0) + sh
        elif act == "SELL":
            running_cash += amt
            holding_shares[tk] = max(0, holding_shares.get(tk, 0) - sh)

        est_eq = running_cash + sum(
            holding_shares.get(t, 0) * last_price_by_ticker.get(t, 0.0)
            for t in holding_shares
            if holding_shares.get(t, 0) > 0
        )
        rows_eq.append({"time": str(row["timestamp"])[:16], "equity": est_eq})

    rows_eq.append({"time": "現在(時価)", "equity": current_equity})
    return rows_eq


def calculate_portfolio_metrics(eng: str, initial_capital: float = 1000000.0) -> dict:
    """
    ポートフォリオの取引履歴から研究用パフォーマンス指標を精密算出
    - 勝率 (Win Rate %)
    - プロフィットファクター (Profit Factor = 総利益 ÷ 総損失)
    - 最大ドローダウン (Max Drawdown: MDD %)
    """
    conn = get_db()
    df_t = pd.read_sql_query(f"SELECT timestamp, ticker, action, shares, price, total_amount FROM trade_history_{eng} ORDER BY id ASC;", conn)
    conn.close()

    cash, pos_list, current_equity = get_portfolio_status(eng)

    if df_t.empty:
        return {
            "equity": current_equity,
            "return_pct": ((current_equity - initial_capital) / initial_capital) * 100.0,
            "trades": 0, "completed_trades": 0, "wins": 0, "losses": 0,
            "win_rate": 0.0, "profit_factor": 0.0, "max_drawdown": 0.0,
            "gross_profit": 0.0, "gross_loss": 0.0
        }

    buy_queues = {}
    gross_profit = 0.0
    gross_loss = 0.0
    wins = 0
    losses = 0
    completed_trades = 0

    for _, row in df_t.iterrows():
        tk = row["ticker"]
        act = row["action"]
        sh = row["shares"]
        pr = row["price"]

        if act == "BUY":
            if tk not in buy_queues: buy_queues[tk] = []
            buy_queues[tk].append({"shares": sh, "price": pr})
        elif act == "SELL":
            remain_to_match = sh
            trade_cost = 0.0
            queue = buy_queues.get(tk, [])
            while queue and remain_to_match > 0:
                head = queue[0]
                matched_sh = min(head["shares"], remain_to_match)
                trade_cost += matched_sh * head["price"]
                head["shares"] -= matched_sh
                remain_to_match -= matched_sh
                if head["shares"] <= 0:
                    queue.pop(0)
            trade_revenue = sh * pr
            pnl = trade_revenue - trade_cost
            completed_trades += 1
            if pnl > 0:
                wins += 1
                gross_profit += pnl
            elif pnl < 0:
                losses += 1
                gross_loss += abs(pnl)

    eq_history = _build_portfolio_equity_history(df_t, current_equity, initial_capital=initial_capital)
    equity_curve = [pt["equity"] for pt in eq_history]

    peak = equity_curve[0]
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak: peak = eq
        if peak > 0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd: max_dd = dd

    win_rate = (wins / completed_trades * 100.0) if completed_trades > 0 else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)
    return {
        "equity": current_equity,
        "return_pct": ((current_equity - initial_capital) / initial_capital) * 100.0,
        "trades": len(df_t),
        "completed_trades": completed_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": max_dd,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss
    }

def reset_portfolio(eng: str):
    conn = get_db(); c = conn.cursor()
    c.execute(f"UPDATE portfolio_cash_{eng} SET balance=1000000.0 WHERE id=1;")
    c.execute(f"DELETE FROM portfolio_positions_{eng};")
    c.execute(f"DELETE FROM trade_history_{eng};")
    conn.commit(); conn.close()

# ==============================================================================
# 11. 3エンジン同時自動売買ループ（個性化RAG & ロスカット対応）
# ==============================================================================
def run_all_engines_autopilot(
    watchlist, strategy, all_docs,
    ollama_enabled, ollama_model,
    cloud_enabled, cloud_provider, cloud_api_key,
    status_ph=None, interval=300, cloud_model="",
    enable_risk_mgmt=False
):
    logs = []

    # ── 1. 緊急ロスカットチェック（保有株の-5%下落を自動強制売却・有効時のみ） ───
    if enable_risk_mgmt:
        if status_ph: status_ph.info("🛡️ 保有ポジションの緊急ロスカット(-5%)チェック中...")
        for eng_k in ["python", "ollama", "cloud"]:
            cut_logs = check_emergency_stop_loss(eng_k)
            logs.extend(cut_logs)

    # ── 2. Pythonスクリーニング（全銘柄・純テクニカル超高速） ────────────────
    if status_ph: status_ph.info("⚙️ Pythonプログラムで純テクニカル全銘柄スキャン中...")
    df_scan = scan_stocks_python(watchlist, strategy, all_docs)
    if df_scan.empty: return logs, None, None, None

    for _, row in df_scan.iterrows():
        if row["py_action"] in ("BUY","SELL"):
            l = execute_trade_for_engine("python", row["ticker"], row["py_action"],
                                         row["price"], f"[Python] {row['py_reason']}")
            if l: logs.append(l)

    # ── 3. 巡回間隔に応じたLLM推論銘柄数の動的決定 ───────────────────────────
    if interval >= 3600:
        max_llm = len(watchlist)
        scope_label = f"全{len(watchlist)}銘柄"
    elif interval >= 1800:
        max_llm = len(watchlist)
        scope_label = f"全{len(watchlist)}銘柄"
    elif interval >= 900:
        max_llm = 15
        scope_label = "上位15銘柄"
    else:
        max_llm = 5
        scope_label = "上位5銘柄"

    # ── 4. Ollama LLM推論（企業分析・一次IR特化RAG） ─────────────────────────
    ollama_results = {}
    if ollama_enabled:
        if not get_ollama_models():
            logs.append("⚠️ [Ollama] サーバー未起動またはモデル未導入のため、この回のOllama推論をスキップしました。")
        else:
            target_rows = df_scan.head(max_llm)
            if status_ph:
                rem_sec = len(target_rows) * 10
                status_ph.info(f"Ollama({ollama_model})で企業IR分析中 ({scope_label}・残り約{rem_sec}秒)...")
            ol_consec_err = 0
            for _, row in target_rows.iterrows():
                tk = row["ticker"]
                rag_str, _ = get_rag_context_ollama(tk, all_docs, top_k=4)
                sma20_val = row["price"] / (1 + row["sma_diff"] / 100.0) if row["sma_diff"] != -100 else row["price"]
                res = query_ollama(ollama_model, tk, row["price"], sma20_val,
                                   row["rsi"], rag_str, strategy, timeout=30)
                ollama_results[tk] = res
                if res.get("status") == "ok":
                    ol_consec_err = 0
                    if res["action"] in ("BUY", "SELL"):
                        l = execute_trade_for_engine("ollama", tk, res["action"], row["price"],
                                                     f"[Ollama] {res['reason']}")
                        if l: logs.append(l)
                else:
                    ol_consec_err += 1
                    err_msg = res.get("message", "不明なエラー")
                    logs.append(f"⚠️ [Ollama] {tk}: {err_msg}")
                    if "Ollama未起動" in err_msg or ol_consec_err >= 2:
                        logs.append("⚠️ [Ollama] 連続エラーのため残りの銘柄推論を中断しました。")
                        break

    # ── 5. クラウドAI推論（大局マクロ・世界情勢特化RAG） ─────────────────────
    cloud_results = {}
    if cloud_enabled:
        if not _sanitize_api_key(cloud_api_key) and not _get_env_api_key(cloud_provider)[0]:
            logs.append(f"⚠️ [{cloud_provider}] APIキーが未設定のため、クラウドAI推論をスキップしました。")
        else:
            target_rows = df_scan.head(max_llm)
            if status_ph:
                status_ph.info(f"{cloud_provider}でマクロ大局分析中 ({scope_label})...")
            cl_consec_err = 0
            for _, row in target_rows.iterrows():
                tk = row["ticker"]
                rag_str, _ = get_rag_context_cloud(tk, all_docs, top_k=4)
                sma20_val = row["price"] / (1 + row["sma_diff"] / 100.0) if row["sma_diff"] != -100 else row["price"]
                res = query_cloud(cloud_provider, cloud_api_key, tk, row["price"],
                                  sma20_val, row["rsi"], rag_str, strategy, model=cloud_model)
                cloud_results[tk] = res
                if res.get("status") == "ok":
                    cl_consec_err = 0
                    if res["action"] in ("BUY", "SELL"):
                        l = execute_trade_for_engine("cloud", tk, res["action"], row["price"],
                                                     f"[Cloud] {res['reason']}")
                        if l: logs.append(l)
                else:
                    cl_consec_err += 1
                    err_msg = res.get("message", "不明なエラー")
                    logs.append(f"⚠️ [{cloud_provider}] {tk}: {err_msg.splitlines()[0]}")
                    if cl_consec_err >= 2:
                        logs.append(f"⚠️ [{cloud_provider}] 連続エラーのため残りの銘柄推論を中断しました。")
                        break

    return logs, df_scan, ollama_results, cloud_results

# ==============================================================================
# 12. バックテスト（純化Python / 個別RAG / -5%ロスカット / PF / MDD / 自動保存対応）
# ==============================================================================
BACKTEST_RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest_results")


def _format_rag_news_items(docs: list, empty_note: str = "該当ニュースなし") -> tuple[list[dict], str]:
    """RAGで参照したニュース一覧から軽量な記録用リストと要約テキストを生成する"""
    if not docs:
        return [], empty_note
    items = []
    parts = []
    for d in docs:
        item = {
            "ticker": str(d.get("ticker", "")),
            "source": str(d.get("source", "")),
            "title": str(d.get("title", "")),
            "vscore": float(d.get("vscore", 0.0)),
        }
        items.append(item)
        parts.append(f"[{item['source']}] {item['title']} (一致度:{item['vscore']:.1f}%)")
    return items, " / ".join(parts)


def _merge_rag_summary(buy_summary: str, sell_summary: str) -> str:
    """買い時・売り時のRAG要約を重複なく結合する"""
    if not buy_summary and not sell_summary:
        return "—"
    if buy_summary == sell_summary or not sell_summary:
        return buy_summary or "—"
    if not buy_summary:
        return sell_summary
    return f"買時: {buy_summary} || 売時: {sell_summary}"


def _build_backtest_snapshot(
    history: list,
    engines: dict,
    initial_capital: float,
    ol_aborted_msg: str = "",
    cl_aborted_msg: str = "",
    rag_by_engine: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """現在のシミュレーション履歴から結果DataFrameと統計辞書を構築する"""
    df_res = pd.DataFrame(history).set_index("Date")
    stats = {}
    rag_by_engine = rag_by_engine or {}

    for name, eng in engines.items():
        final = float(df_res.iloc[-1][f"{name}_Equity"])
        completed_trades = eng["trades"] // 2
        wt = (eng["wins"] / completed_trades) * 100.0 if completed_trades > 0 else 0.0
        pf = (eng["gross_profit"] / eng["gross_loss"]) if eng["gross_loss"] > 0 else (99.9 if eng["gross_profit"] > 0 else 0.0)

        eq_series = df_res[f"{name}_Equity"]
        roll_max = eq_series.cummax()
        drawdowns = (roll_max - eq_series) / roll_max * 100.0
        max_dd = float(drawdowns.max()) if not drawdowns.empty else 0.0

        loss_trades = [t for t in eng["trade_records"] if t["is_loss"]]
        stop_loss_trades = [t for t in loss_trades if t["is_stop_loss"]]
        signal_loss_trades = [t for t in loss_trades if not t["is_stop_loss"]]
        rag_items, rag_summary = rag_by_engine.get(name, ([], "—"))

        stats[name] = {
            "final": final,
            "return": ((final - initial_capital) / initial_capital) * 100.0,
            "trades": eng["trades"],
            "winrate": wt,
            "profit_factor": pf,
            "max_drawdown": max_dd,
            "trade_records": list(eng["trade_records"]),
            "decision_logs": list(eng.get("decision_logs", [])),
            "loss_trades": loss_trades,
            "stop_loss_count": len(stop_loss_trades),
            "signal_loss_count": len(signal_loss_trades),
            "stop_loss_amt": sum(abs(t["pnl"]) for t in stop_loss_trades),
            "signal_loss_amt": sum(abs(t["pnl"]) for t in signal_loss_trades),
            "gross_profit": eng["gross_profit"],
            "gross_loss": eng["gross_loss"],
            "rag_news": rag_items,
            "rag_news_summary": rag_summary,
            "error_note": ol_aborted_msg if name == "Ollama" else (cl_aborted_msg if name == "Cloud" else ""),
        }
    return df_res, stats


def _serialize_backtest_payload(btr: dict, status: str = "completed", run_id: int | None = None, run_key: str = "") -> dict:
    """DataFrameを含むバックテスト結果辞書をJSON保存可能な辞書へ変換する"""
    ser_results = {}
    res_by_tk = btr.get("results_by_ticker", {})
    for tk, tk_data in res_by_tk.items():
        df_r = tk_data.get("df_res")
        df_records = []
        if isinstance(df_r, pd.DataFrame) and not df_r.empty:
            df_tmp = df_r.copy()
            df_tmp.index = [str(idx)[:10] for idx in df_tmp.index]
            df_tmp.index.name = "Date"
            df_records = df_tmp.reset_index().to_dict(orient="records")
        ser_results[tk] = {
            "n_days": int(tk_data.get("n_days", len(df_records))),
            "df_records": df_records,
            "stats": tk_data.get("stats", {}),
        }

    return {
        "run_id": run_id,
        "run_key": run_key or btr.get("run_key", ""),
        "status": status,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tickers": list(btr.get("tickers", list(ser_results.keys()))),
        "strategy_label": btr.get("strategy_label", ""),
        "mode_label": btr.get("mode_label", ""),
        "period_days": int(btr.get("period_days", 120)),
        "initial_cap": float(btr.get("initial_cap", 1000000.0)),
        "ollama_model": btr.get("ollama_model", ""),
        "cloud_provider": btr.get("cloud_provider", ""),
        "cloud_model": btr.get("cloud_model", ""),
        "results_by_ticker": ser_results,
    }


def _deserialize_backtest_payload(payload: dict) -> dict:
    """JSON保存されたバックテスト結果辞書をUI描画可能な形式へ復元する"""
    results_by_ticker = {}
    for tk, tk_data in payload.get("results_by_ticker", {}).items():
        recs = tk_data.get("df_records", [])
        if recs:
            df_r = pd.DataFrame(recs)
            if "Date" in df_r.columns:
                df_r["Date"] = pd.to_datetime(df_r["Date"])
                df_r = df_r.set_index("Date")
        else:
            df_r = pd.DataFrame()
        results_by_ticker[tk] = {
            "df_res": df_r,
            "stats": tk_data.get("stats", {}),
            "n_days": int(tk_data.get("n_days", len(df_r))),
        }

    tks = payload.get("tickers") or list(results_by_ticker.keys())
    first_tk = tks[0] if tks else ""
    first_data = results_by_ticker.get(first_tk, {"df_res": pd.DataFrame(), "stats": {}, "n_days": 0})
    return {
        "run_id": payload.get("run_id"),
        "run_key": payload.get("run_key", ""),
        "status": payload.get("status", "completed"),
        "export_json_path": payload.get("export_json_path", ""),
        "is_multi": len(results_by_ticker) > 1,
        "results_by_ticker": results_by_ticker,
        "tickers": tks,
        "strategy_label": payload.get("strategy_label", ""),
        "mode_label": payload.get("mode_label", ""),
        "period_days": int(payload.get("period_days", 120)),
        "initial_cap": float(payload.get("initial_cap", 1000000.0)),
        "ollama_model": payload.get("ollama_model", ""),
        "cloud_provider": payload.get("cloud_provider", ""),
        "cloud_model": payload.get("cloud_model", ""),
        "df_res": first_data["df_res"],
        "stats": first_data["stats"],
        "ticker": first_tk,
        "n_days": first_data["n_days"],
    }


def _export_backtest_json(payload: dict, run_ts: str = "", out_dir: str | None = None) -> str:
    """バックテスト結果を backtest_results/backtest_YYYYMMDD_HHMM.json へ出力する"""
    target_dir = out_dir or BACKTEST_RESULTS_DIR
    os.makedirs(target_dir, exist_ok=True)
    ts_part = run_ts or datetime.now().strftime("%Y%m%d_%H%M")
    filename = f"backtest_{ts_part}.json"
    out_path = os.path.join(target_dir, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    return out_path


def create_backtest_run(
    target_tickers: list,
    strategy_label: str,
    mode_label: str,
    period_days: int,
    initial_cap: float,
    ollama_model: str,
    cloud_provider: str,
    cloud_model: str,
    db_path: str | None = None,
) -> tuple[int, str, str]:
    """バックテスト開始時に running 状態の履歴レコードを作成する"""
    ts_part = datetime.now().strftime("%Y%m%d_%H%M")
    run_key = f"bt_{ts_part}_{uuid.uuid4().hex[:6]}"
    conn = sqlite3.connect(db_path) if db_path else get_db()
    c = conn.cursor()
    c.execute(
        """INSERT INTO backtest_runs
           (run_key, status, strategy_label, mode_label, period_days, initial_cap,
            ollama_model, cloud_provider, cloud_model, target_tickers, completed_tickers, results_json)
           VALUES (?, 'running', ?, ?, ?, ?, ?, ?, ?, ?, '[]', '{}');""",
        (
            run_key, strategy_label, mode_label, int(period_days), float(initial_cap),
            ollama_model, cloud_provider, cloud_model,
            json.dumps(list(target_tickers), ensure_ascii=False),
        ),
    )
    run_id = int(c.lastrowid)
    conn.commit()
    conn.close()
    return run_id, run_key, ts_part


def save_backtest_progress(
    run_id: int,
    run_key: str,
    status: str,
    btr: dict,
    run_ts: str = "",
    error_message: str = "",
    export_json: bool = False,
    db_path: str | None = None,
    out_dir: str | None = None,
) -> str:
    """バックテストの途中経過または完了結果をDB（backtest_runs / backtest_trades）へ保存する"""
    payload = _serialize_backtest_payload(btr, status=status, run_id=run_id, run_key=run_key)
    export_path = ""
    if export_json and payload.get("results_by_ticker"):
        export_path = _export_backtest_json(payload, run_ts=run_ts, out_dir=out_dir)
        payload["export_json_path"] = export_path

    completed_tks = list(payload.get("results_by_ticker", {}).keys())
    trade_rows = []
    for tk, tk_data in payload.get("results_by_ticker", {}).items():
        stats_t = tk_data.get("stats", {})
        for eng_name, s_data in stats_t.items():
            eng_rag_json = json.dumps(s_data.get("rag_news", []), ensure_ascii=False)
            for tr in s_data.get("trade_records", []):
                rag_items = tr.get("buy_rag_news") or tr.get("sell_rag_news") or s_data.get("rag_news", [])
                rag_sum = tr.get("rag_news_summary") or s_data.get("rag_news_summary", "—")
                trade_rows.append((
                    run_id, tk, eng_name, "TRADE",
                    str(tr.get("sell_date", "")), "SELL",
                    int(tr.get("shares", 0)), float(tr.get("sell_price", 0.0)),
                    str(tr.get("buy_date", "")), str(tr.get("sell_date", "")),
                    float(tr.get("buy_price", 0.0)), float(tr.get("sell_price", 0.0)),
                    float(tr.get("pnl", 0.0)), float(tr.get("pnl_pct", 0.0)),
                    1 if tr.get("is_stop_loss") else 0,
                    str(tr.get("buy_reason", "")), str(tr.get("sell_reason", "")),
                    str(tr.get("sell_reason", "")),
                    json.dumps(rag_items, ensure_ascii=False), str(rag_sum),
                ))
            for dl in s_data.get("decision_logs", []):
                trade_rows.append((
                    run_id, tk, eng_name, "SIGNAL",
                    str(dl.get("date", "")), str(dl.get("action", "HOLD")),
                    0, float(dl.get("price", 0.0)),
                    "", "", 0.0, 0.0, 0.0, 0.0, 0,
                    "", "", str(dl.get("reason", "")),
                    eng_rag_json, str(dl.get("rag_news_summary", s_data.get("rag_news_summary", "—"))),
                ))

    conn = sqlite3.connect(db_path) if db_path else get_db()
    c = conn.cursor()
    c.execute(
        """UPDATE backtest_runs
           SET status=?, completed_tickers=?, results_json=?, export_json_path=?,
               error_message=?, updated_at=CURRENT_TIMESTAMP
           WHERE id=?;""",
        (
            status,
            json.dumps(completed_tks, ensure_ascii=False),
            json.dumps(payload, ensure_ascii=False, default=str),
            export_path,
            error_message,
            run_id,
        ),
    )
    c.execute("DELETE FROM backtest_trades WHERE run_id=?;", (run_id,))
    if trade_rows:
        c.executemany(
            """INSERT INTO backtest_trades
               (run_id, ticker, engine, record_type, trade_date, action, shares, price,
                buy_date, sell_date, buy_price, sell_price, pnl, pnl_pct, is_stop_loss,
                buy_reason, sell_reason, reason, rag_news_json, rag_news_summary)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?);""",
            trade_rows,
        )
    conn.commit()
    conn.close()
    return export_path


def list_saved_backtest_runs(limit: int = 30, db_path: str | None = None) -> list[dict]:
    """DBに保存されているバックテスト履歴一覧を取得する"""
    conn = sqlite3.connect(db_path) if db_path else get_db()
    conn.row_factory = sqlite3.Row
    rows = conn.cursor().execute(
        """SELECT id, run_key, status, strategy_label, mode_label, period_days,
                  initial_cap, target_tickers, completed_tickers, export_json_path,
                  error_message, created_at, updated_at
           FROM backtest_runs
           WHERE completed_tickers != '[]' OR status = 'completed'
           ORDER BY id DESC LIMIT ?;""",
        (limit,),
    ).fetchall()
    conn.close()
    result = []
    for r in rows:
        try:
            comp = json.loads(r["completed_tickers"] or "[]")
        except Exception:
            comp = []
        result.append({
            "id": int(r["id"]),
            "run_key": r["run_key"],
            "status": r["status"],
            "strategy_label": r["strategy_label"],
            "mode_label": r["mode_label"],
            "period_days": int(r["period_days"]),
            "initial_cap": float(r["initial_cap"]),
            "completed_tickers": comp,
            "export_json_path": r["export_json_path"] or "",
            "error_message": r["error_message"] or "",
            "created_at": str(r["created_at"])[:16],
            "updated_at": str(r["updated_at"])[:16],
        })
    return result


def load_backtest_run(run_id: int, db_path: str | None = None) -> dict | None:
    """指定IDのバックテスト履歴をDBから復元する"""
    conn = sqlite3.connect(db_path) if db_path else get_db()
    conn.row_factory = sqlite3.Row
    row = conn.cursor().execute("SELECT * FROM backtest_runs WHERE id=?;", (run_id,)).fetchone()
    conn.close()
    if not row or not row["results_json"]:
        return None
    try:
        payload = json.loads(row["results_json"])
    except Exception:
        return None
    payload["run_id"] = int(row["id"])
    payload["run_key"] = row["run_key"]
    payload["status"] = row["status"]
    payload["export_json_path"] = row["export_json_path"] or payload.get("export_json_path", "")
    return _deserialize_backtest_payload(payload)


def _build_backtest_zip_bytes(btr: dict, label_map: dict | None = None) -> bytes:
    """
    バックテスト全結果を summary.csv / details.csv / trades.csv の3ファイルにまとめ、
    Excel文字化け対策済み(UTF-8 BOM)のZIPバイナリを生成する。
    """
    label_map = label_map or {}
    saved_cap = float(btr.get("initial_cap", 1000000.0))
    tks = btr.get("tickers", [])
    res_by_tk = btr.get("results_by_ticker", {})

    summary_rows = []
    details_rows = []
    trade_rows = []

    for tk in tks:
        tk_data = res_by_tk.get(tk)
        if not tk_data:
            continue
        df_res_t = tk_data.get("df_res")
        stats_t = tk_data.get("stats", {})

        bh_f = float(df_res_t.iloc[-1]["BH_Equity"]) if isinstance(df_res_t, pd.DataFrame) and not df_res_t.empty else saved_cap
        bh_r = ((bh_f - saved_cap) / saved_cap) * 100.0 if saved_cap > 0 else 0.0
        if isinstance(df_res_t, pd.DataFrame) and not df_res_t.empty and "BH_Equity" in df_res_t.columns:
            bh_ser = df_res_t["BH_Equity"]
            bh_dd = (bh_ser.cummax() - bh_ser) / bh_ser.cummax() * 100.0
            bh_mdd = float(bh_dd.max()) if not bh_dd.empty else 0.0
        else:
            bh_mdd = 0.0

        py_r = stats_t.get("Python", {}).get("return", 0.0)
        ol_key = "Ollama" if "Ollama" in stats_t else "Ollama代理"
        ol_r = stats_t.get(ol_key, {}).get("return", 0.0) if ol_key in stats_t else None
        cl_key = "Cloud" if "Cloud" in stats_t else "クラウドAI代理"
        cl_r = stats_t.get(cl_key, {}).get("return", 0.0) if cl_key in stats_t else None

        candidates = [("Python", py_r), ("Buy&Hold", bh_r)]
        if ol_r is not None:
            candidates.append((ol_key, ol_r))
        if cl_r is not None:
            candidates.append((cl_key, cl_r))
        best_eng, best_val = max(candidates, key=lambda x: x[1])

        summary_rows.append({
            "銘柄": tk,
            "Buy&Hold収益率(%)": round(bh_r, 2),
            "Python収益率(%)": round(py_r, 2),
            "Ollama収益率(%)": round(ol_r, 2) if ol_r is not None else "",
            "Cloud収益率(%)": round(cl_r, 2) if cl_r is not None else "",
            "最高成績エンジン": best_eng,
            "最高収益率(%)": round(best_val, 2),
            "Python勝率(%)": round(stats_t.get("Python", {}).get("winrate", 0.0), 1),
            "Ollama勝率(%)": round(stats_t.get(ol_key, {}).get("winrate", 0.0), 1) if ol_key in stats_t else "",
            "Cloud勝率(%)": round(stats_t.get(cl_key, {}).get("winrate", 0.0), 1) if cl_key in stats_t else "",
        })

        for eng_k, s in stats_t.items():
            details_rows.append({
                "銘柄": tk,
                "エンジン": label_map.get(eng_k, eng_k),
                "初期資本(円)": round(saved_cap, 0),
                "最終資産(円)": round(float(s.get("final", saved_cap)), 0),
                "収益率(%)": round(float(s.get("return", 0.0)), 2),
                "vs_Buy&Hold(円)": round(float(s.get("final", saved_cap)) - bh_f, 0),
                "勝率(%)": round(float(s.get("winrate", 0.0)), 1),
                "PF": round(float(s.get("profit_factor", 0.0)), 2),
                "最大ドローダウン(%)": round(float(s.get("max_drawdown", 0.0)), 2),
                "取引回数": int(s.get("trades", 0)),
                "総利益(円)": round(float(s.get("gross_profit", 0.0)), 0),
                "総損失(円)": round(float(s.get("gross_loss", 0.0)), 0),
                "ロスカット回数": int(s.get("stop_loss_count", 0)),
                "ロスカット損失計(円)": round(float(s.get("stop_loss_amt", 0.0)), 0),
                "シグナル手仕舞い損失回数": int(s.get("signal_loss_count", 0)),
                "シグナル手仕舞い損失計(円)": round(float(s.get("signal_loss_amt", 0.0)), 0),
                "参考ニュース概要(RAG)": s.get("rag_news_summary", "—"),
            })
        details_rows.append({
            "銘柄": tk,
            "エンジン": "Buy&Hold",
            "初期資本(円)": round(saved_cap, 0),
            "最終資産(円)": round(bh_f, 0),
            "収益率(%)": round(bh_r, 2),
            "vs_Buy&Hold(円)": 0,
            "勝率(%)": "",
            "PF": "",
            "最大ドローダウン(%)": round(bh_mdd, 2),
            "取引回数": 1,
            "総利益(円)": "",
            "総損失(円)": "",
            "ロスカット回数": "",
            "ロスカット損失計(円)": "",
            "シグナル手仕舞い損失回数": "",
            "シグナル手仕舞い損失計(円)": "",
            "参考ニュース概要(RAG)": "—",
        })

        for eng_k, s in stats_t.items():
            eng_lbl = label_map.get(eng_k, eng_k)
            for tr in s.get("trade_records", []):
                trade_rows.append({
                    "銘柄": tk,
                    "エンジン": eng_lbl,
                    "記録種別": "約定トレード",
                    "日付": tr.get("sell_date", ""),
                    "売買判断": "SELL(決済)",
                    "買付日": tr.get("buy_date", ""),
                    "売却日": tr.get("sell_date", ""),
                    "株数": int(tr.get("shares", 0)),
                    "買値(円)": round(float(tr.get("buy_price", 0.0)), 2),
                    "売値(円)": round(float(tr.get("sell_price", 0.0)), 2),
                    "損益額(円)": round(float(tr.get("pnl", 0.0)), 0),
                    "損益率(%)": round(float(tr.get("pnl_pct", 0.0)), 2),
                    "損切り発動": "はい" if tr.get("is_stop_loss") else "いいえ",
                    "買い根拠": tr.get("buy_reason", ""),
                    "売り根拠": tr.get("sell_reason", ""),
                    "判断理由": tr.get("sell_reason", ""),
                    "参考ニュース(RAG)": tr.get("rag_news_summary") or s.get("rag_news_summary", "—"),
                })
            for dl in s.get("decision_logs", []):
                trade_rows.append({
                    "銘柄": tk,
                    "エンジン": eng_lbl,
                    "記録種別": "日次判断",
                    "日付": dl.get("date", ""),
                    "売買判断": dl.get("action", "HOLD"),
                    "買付日": "",
                    "売却日": "",
                    "株数": "",
                    "買値(円)": "",
                    "売値(円)": round(float(dl.get("price", 0.0)), 2),
                    "損益額(円)": "",
                    "損益率(%)": "",
                    "損切り発動": "",
                    "買い根拠": "",
                    "売り根拠": "",
                    "判断理由": dl.get("reason", ""),
                    "参考ニュース(RAG)": dl.get("rag_news_summary") or s.get("rag_news_summary", "—"),
                })

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.csv", pd.DataFrame(summary_rows).to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("details.csv", pd.DataFrame(details_rows).to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("trades.csv", pd.DataFrame(trade_rows).to_csv(index=False).encode("utf-8-sig"))
    buf.seek(0)
    return buf.getvalue()


def run_triple_backtest(
    df: pd.DataFrame, ticker: str, all_docs: list,
    lt_score: float = 50.0, initial_capital: float = 1000000.0, strategy: str = "ハイブリッド",
    use_real_ai: bool = False,
    ollama_enabled: bool = False, ollama_model: str = "",
    cloud_enabled: bool = False, cloud_provider: str = "", cloud_api_key: str = "", cloud_model: str = "",
    progress_bar=None, status_text=None, enable_stop_loss: bool = False,
    on_checkpoint=None
):
    df_bt = df.dropna(subset=["SMA20","RSI"]).copy()
    total_steps = len(df_bt)
    if total_steps < 5: return None, None, "データ不足（最低5営業日必要）"

    first_c = float(df_bt.iloc[0]["Close"])
    bh_sh = int(initial_capital // first_c); bh_cash = initial_capital - bh_sh * first_c

    eng_keys = ["Python"]
    if use_real_ai:
        if ollama_enabled: eng_keys.append("Ollama")
        if cloud_enabled and cloud_api_key.strip(): eng_keys.append("Cloud")
    else:
        eng_keys.extend(["Ollama代理", "クラウドAI代理"])

    engines = {
        k: {
            "cash": initial_capital, "shares": 0, "in_pos": False,
            "last_buy": 0.0, "trades": 0, "wins": 0, "losses": 0,
            "gross_profit": 0.0, "gross_loss": 0.0,
            "trade_records": [],
            "decision_logs": [],
            "open_trade": None
        } for k in eng_keys
    }
    history = []

    # エンジン別に特化したRAGコンテキスト（タイトル・情報源・一致度も保持）
    rag_ol, top_ol_docs = get_rag_context_ollama(ticker, all_docs, top_k=3)
    rag_cl, top_cl_docs = get_rag_context_cloud(ticker, all_docs, top_k=3)
    ol_rag_items, ol_rag_summary = _format_rag_news_items(top_ol_docs, "該当IRニュースなし")
    cl_rag_items, cl_rag_summary = _format_rag_news_items(top_cl_docs, "該当マクロニュースなし")
    rag_by_engine = {
        "Python": ([], "ニュース不参照（純テクニカル）"),
        "Ollama": (ol_rag_items, ol_rag_summary),
        "Ollama代理": (ol_rag_items, ol_rag_summary),
        "Cloud": (cl_rag_items, cl_rag_summary),
        "クラウドAI代理": (cl_rag_items, cl_rag_summary),
    }

    ol_consec_err = 0
    cl_consec_err = 0
    ol_aborted_msg = ""
    cl_aborted_msg = ""

    start_time = time.time()
    for idx, (date, row) in enumerate(df_bt.iterrows()):
        c = float(row["Close"]); s = float(row["SMA20"]); r = float(row["RSI"])
        date_str = str(date)[:10]

        if progress_bar and status_text:
            pct = (idx + 1) / total_steps
            elapsed = time.time() - start_time
            avg_per_step = elapsed / (idx + 1)
            remaining_sec = int(avg_per_step * (total_steps - (idx + 1)))
            status_text.markdown(f"⏳ **検証中:** {date_str} (進捗: {idx+1}/{total_steps}営業日) — 残り予想時間: 約 **{remaining_sec}秒**")
            progress_bar.progress(pct)

        # ── 各エンジンの判断決定（判断アクション & 理由の保持） ──
        decisions = {}

        # 1. Python (純テクニカル・ニュース完全不参照)
        py_res = query_python(c, s, r, strategy=strategy)
        decisions["Python"] = {
            "action": py_res.get("action", "HOLD"),
            "reason": py_res.get("reason", "純テクニカル判定")
        }

        if use_real_ai:
            # 2. Ollama (企業IR特化RAG)
            if ollama_enabled and "Ollama" in engines:
                if ol_aborted_msg:
                    decisions["Ollama"] = {"action": "HOLD", "reason": ol_aborted_msg}
                else:
                    ol_res = query_ollama(ollama_model, ticker, c, s, r, rag_ol, strategy, timeout=25)
                    if ol_res.get("status") == "ok":
                        ol_consec_err = 0
                        decisions["Ollama"] = {
                            "action": ol_res.get("action", "HOLD"),
                            "reason": ol_res.get("reason", "企業IR推論")
                        }
                    else:
                        ol_consec_err += 1
                        err_short = ol_res.get("message", "エラー").splitlines()[0]
                        decisions["Ollama"] = {"action": "HOLD", "reason": f"推論エラー: {err_short}"}
                        if "Ollama未起動" in err_short or ol_consec_err >= 3:
                            ol_aborted_msg = f"連続エラーにより中断 ({err_short})"

            # 3. クラウドAI (マクロ世界情勢特化RAG)
            if cloud_enabled and "Cloud" in engines:
                if cl_aborted_msg:
                    decisions["Cloud"] = {"action": "HOLD", "reason": cl_aborted_msg}
                else:
                    cl_res = query_cloud(cloud_provider, cloud_api_key, ticker, c, s, r, rag_cl, strategy, model=cloud_model)
                    if cl_res.get("status") == "ok":
                        cl_consec_err = 0
                        decisions["Cloud"] = {
                            "action": cl_res.get("action", "HOLD"),
                            "reason": cl_res.get("reason", "マクロ大局推論")
                        }
                        time.sleep(1.2)
                    else:
                        cl_consec_err += 1
                        err_short = cl_res.get("message", "エラー").splitlines()[0]
                        decisions["Cloud"] = {"action": "HOLD", "reason": f"APIエラー: {err_short}"}
                        if cl_consec_err >= 3:
                            cl_aborted_msg = f"連続エラーにより中断 ({err_short})"
        else:
            # 高速近似ルール（エントリー/イグジット理由付き）
            sma_d_pct = ((c - s) / s * 100.0) if s > 0 else 0.0
            if strategy == "短期スイング":
                o_buy = r < 35 and c > s * 0.99; o_sell = r > 68
                c_buy = r < 32 and c > s * 0.97; c_sell = r > 70
                o_reas = f"短期反発狙い: RSI={r:.1f} (売られすぎ)" if o_buy else (f"短期過熱手仕舞い: RSI={r:.1f}" if o_sell else "中立維持")
                c_reas = f"過剰売られ反発: RSI={r:.1f}" if c_buy else (f"利確シグナル: RSI={r:.1f}" if c_sell else "中立維持")
            elif strategy == "中長期バリュー":
                o_buy = c > s * 1.01 and r < 58; o_sell = c < s * 0.96
                c_buy = c > s * 1.02 and r < 55; c_sell = c < s * 0.95
                o_reas = f"上昇トレンド追従: SMA乖離={sma_d_pct:+.1f}%" if o_buy else (f"トレンド割れ撤退: SMA乖離={sma_d_pct:+.1f}%" if o_sell else "中立維持")
                c_reas = f"マクロ成長基調: SMA乖離={sma_d_pct:+.1f}%" if c_buy else (f"マクロ悪化懸念: SMA乖離={sma_d_pct:+.1f}%" if c_sell else "中立維持")
            else:
                o_buy = 38 <= r <= 55 and c > s; o_sell = r > 70 or c < s
                c_buy = 40 <= r <= 56 and c > s * 1.005; c_sell = r > 72 or c < s * 0.99
                o_reas = f"押し目買い: RSI={r:.1f} SMA上方" if o_buy else (f"手仕舞い: RSI過熱またはSMA割れ" if o_sell else "中立維持")
                c_reas = f"マクロ好況追従: RSI={r:.1f} SMA上方" if c_buy else (f"マクロ警戒手仕舞い" if c_sell else "中立維持")

            decisions["Ollama代理"] = {"action": "BUY" if o_buy else ("SELL" if o_sell else "HOLD"), "reason": o_reas}
            decisions["クラウドAI代理"] = {"action": "BUY" if c_buy else ("SELL" if c_sell else "HOLD"), "reason": c_reas}

        # ── ポートフォリオ売買シミュレーション & 緊急ロスカット(-5%) ──
        for name, eng in engines.items():
            dec = decisions.get(name, {"action": "HOLD", "reason": ""})
            act = dec["action"]
            reason = dec["reason"]
            cur_rag_items, cur_rag_sum = rag_by_engine.get(name, ([], "—"))

            # 緊急ロスカット判定: enable_stop_lossが有効な場合のみ強制SELL
            is_stop_loss = False
            if enable_stop_loss and eng["in_pos"] and c <= eng["last_buy"] * 0.95:
                act = "SELL"
                is_stop_loss = True
                loss_drop = ((c - eng["last_buy"]) / eng["last_buy"]) * 100.0
                reason = f"[緊急ロスカット発動] 買値から{loss_drop:.1f}%下落（-5%強制損切り）"

            eng["decision_logs"].append({
                "date": date_str,
                "action": act,
                "price": c,
                "reason": reason,
                "rag_news_summary": cur_rag_sum,
            })

            if not eng["in_pos"] and act == "BUY" and eng["cash"] >= c:
                eng["shares"] = int(eng["cash"] // c)
                cost = eng["shares"] * c
                eng["cash"] -= cost
                eng["in_pos"] = True
                eng["last_buy"] = c
                eng["trades"] += 1
                eng["open_trade"] = {
                    "buy_date": date_str,
                    "buy_price": c,
                    "shares": eng["shares"],
                    "buy_cost": cost,
                    "buy_reason": reason,
                    "buy_rag_news": cur_rag_items,
                    "buy_rag_summary": cur_rag_sum,
                }
            elif eng["in_pos"] and act == "SELL":
                pnl = (c - eng["last_buy"]) * eng["shares"]
                pnl_pct = ((c - eng["last_buy"]) / eng["last_buy"]) * 100.0
                revenue = eng["shares"] * c
                buy_rag_items = eng["open_trade"].get("buy_rag_news", []) if eng["open_trade"] else []
                buy_rag_sum = eng["open_trade"].get("buy_rag_summary", "") if eng["open_trade"] else ""

                trade_info = {
                    "buy_date": eng["open_trade"]["buy_date"] if eng["open_trade"] else "—",
                    "sell_date": date_str,
                    "shares": eng["shares"],
                    "buy_price": eng["last_buy"],
                    "sell_price": c,
                    "pnl": pnl,
                    "pnl_pct": pnl_pct,
                    "buy_reason": eng["open_trade"]["buy_reason"] if eng["open_trade"] else "買い判断",
                    "sell_reason": reason,
                    "is_stop_loss": is_stop_loss,
                    "is_loss": (pnl < 0),
                    "buy_rag_news": buy_rag_items,
                    "sell_rag_news": cur_rag_items,
                    "rag_news_summary": _merge_rag_summary(buy_rag_sum, cur_rag_sum),
                }
                eng["trade_records"].append(trade_info)

                if pnl > 0:
                    eng["wins"] += 1
                    eng["gross_profit"] += pnl
                elif pnl < 0:
                    eng["losses"] += 1
                    eng["gross_loss"] += abs(pnl)

                eng["cash"] += revenue
                eng["shares"] = 0
                eng["in_pos"] = False
                eng["open_trade"] = None
                eng["trades"] += 1

        h_item = {"Date": date, "Close": c, "BH_Equity": bh_cash + bh_sh * c}
        for name, eng in engines.items():
            h_item[f"{name}_Equity"] = eng["cash"] + eng["shares"] * c
        history.append(h_item)

        if on_checkpoint and use_real_ai and ((idx + 1) % 5 == 0) and (idx + 1) < total_steps:
            snap_df, snap_stats = _build_backtest_snapshot(
                history, engines, initial_capital, ol_aborted_msg, cl_aborted_msg, rag_by_engine
            )
            on_checkpoint(snap_df, snap_stats)

    df_res, stats = _build_backtest_snapshot(
        history, engines, initial_capital, ol_aborted_msg, cl_aborted_msg, rag_by_engine
    )
    return df_res, stats, None

# ==============================================================================
# XAI共通表示ヘルパー
# 全3エンジンの判断結果を「4ステップ思考プロセス + 最終判断」形式で統一表示する
# Pythonの"step"は計算過程の記録、LLMの"step"は自然言語推論（本物のXAI）
# ==============================================================================
def render_xai_result(res: dict, engine_label: str, engine_color: str):
    """エンジンの判断結果をXAI形式で表示するユーティリティ"""
    if res.get("status") != "ok":
        st.error(f"{engine_label}: {res.get('message','エラー')}")
        return

    action = res["action"]
    badge_class = {"BUY":"badge-buy","SELL":"badge-sell","HOLD":"badge-hold"}.get(action,"badge-hold")
    conf = res.get("confidence", 0.5)

    st.markdown(f'<span class="{badge_class}">▶ {action}</span>', unsafe_allow_html=True)
    st.progress(conf)
    st.caption(f"確信度: {conf*100:.0f}% / テクニカル: {res.get('tech_score',50)}点 / ファンダ: {res.get('fund_score',50)}点")

    # XAI: 4ステップ思考プロセス
    with st.expander("🧠 思考プロセスを見る (XAI)", expanded=True):
        steps = [
            ("1️⃣ テクニカル分析", res.get("step1_technical","—"), "#F59E0B"),
            ("2️⃣ ニュース分析", res.get("step2_news","—"), "#3B82F6"),
            ("3️⃣ リスク評価", res.get("step3_risk","—"), "#EF4444"),
            ("4️⃣ 総合判断", res.get("step4_synthesis","—"), "#10B981"),
        ]
        for label, content, color in steps:
            st.markdown(
                f'<div style="border-left:3px solid {color};padding:.4rem .8rem;margin-bottom:.5rem;'
                f'background:rgba(128,128,128,.05);border-radius:0 6px 6px 0;font-size:.85rem;">'
                f'<strong style="color:{color};">{label}</strong><br>{content}</div>',
                unsafe_allow_html=True
            )
    st.caption(f"📝 要約: {res.get('reason','—')}")


def _render_rag_cards(docs: list, empty_msg: str = "該当ニュースなし"):
    """RAG検索結果のニュースカード一覧を共通フォーマットで安全に描画する"""
    if not docs:
        st.caption(empty_msg)
        return
    for d in docs:
        tk = html.escape(str(d.get("ticker", "")))
        src = html.escape(str(d.get("source", "")))
        title = html.escape(str(d.get("title", "")))
        content = html.escape(str(d.get("content", "")))
        vscore = d.get("vscore", 0.0)
        st.markdown(
            f'<div class="rag-card"><div class="rag-meta"><span>[{tk}] {src}</span>'
            f'<span class="vscore">一致度: {vscore}%</span></div>'
            f'<strong>{title}</strong><br>{content}</div>',
            unsafe_allow_html=True,
        )


def _get_market_status_message() -> str:
    """現在時刻（ローカル時刻）に応じた東証・米国市場の稼働状況案内を返す"""
    now = datetime.now()
    wd = now.weekday()  # 0=Mon ... 6=Sun
    hm = now.hour * 60 + now.minute
    wd_jp = ["月", "火", "水", "木", "金", "土", "日"][wd]
    date_label = f"{now.month}月{now.day}日({wd_jp}) {now.strftime('%H:%M')}"

    if wd >= 5:
        return (
            f"📅 **現在の市場状況 ({date_label})**\n\n"
            "現在は週末のため、東京証券取引所（日本株）・米国市場ともに休場中です。"
            "休場中は株価が直近営業日の終値で静止するため、リアルタイム運用では損益が動きません。\n\n"
            "👉 値動きやAIの勝敗をすぐに試したい場合は **「📊 バックテスト」** タブをご利用ください。"
        )
    tse_open = (9 * 60 <= hm <= 11 * 60 + 30) or (12 * 60 + 30 <= hm <= 15 * 60 + 30)
    us_open = (hm >= 22 * 60 + 30) or (hm <= 6 * 60)
    tse_str = "取引時間中" if tse_open else "時間外"
    us_str = "取引時間中" if us_open else "時間外"
    return (
        f"📅 **現在の市場状況 ({date_label})** — 東証: **{tse_str}** ／ 米国市場(目安): **{us_str}**\n\n"
        "※ 市場の休場・時間外は直近終値ベースになります。過去の値動きで即座に比較検証したい場合は **「📊 バックテスト」** タブをご利用ください。"
    )

def render_single_ticker_backtest(df_res: pd.DataFrame, stats: dict, ticker_name: str, saved_cap: float, label_map: dict, color_map: dict):
    """単一銘柄のバックテスト詳細画面（スコアボード・資産曲線・XAI損失分析）を描画するヘルパー"""
    bh_final = float(df_res.iloc[-1]["BH_Equity"])
    bh_ret = ((bh_final - saved_cap) / saved_cap) * 100.0

    rows = []
    bh_series = df_res["BH_Equity"]
    bh_roll_max = bh_series.cummax()
    bh_drawdowns = (bh_roll_max - bh_series) / bh_roll_max * 100.0
    bh_mdd = float(bh_drawdowns.max()) if not bh_drawdowns.empty else 0.0

    for k, s in stats.items():
        lbl = label_map.get(k, k)
        vs_bh = s["final"] - bh_final
        pf_str = f"{s['profit_factor']:.2f}" if s['profit_factor'] < 90 else "∞ (無敗)"
        rows.append({
            "エンジン": lbl,
            "最終資産(円)": f"{s['final']:,.0f}",
            "収益率": f"{s['return']:+.2f}%",
            "vs Buy&Hold": f"{vs_bh:+,.0f}円",
            "勝率": f"{s['winrate']:.1f}%",
            "PF (総利益/総損失)": pf_str,
            "最大ドローダウン (MDD)": f"{s['max_drawdown']:.2f}%",
            "取引回数": s["trades"]
        })
    rows.append({
        "エンジン": "📌 Buy&Hold (単に保有し続けた場合)",
        "最終資産(円)": f"{bh_final:,.0f}",
        "収益率": f"{bh_ret:+.2f}%",
        "vs Buy&Hold": "—",
        "勝率": "—",
        "PF (総利益/総損失)": "—",
        "最大ドローダウン (MDD)": f"{bh_mdd:.2f}%",
        "取引回数": "1"
    })
    st.dataframe(pd.DataFrame(rows).set_index("エンジン"), use_container_width=True)
    any_sl = any(s.get("stop_loss_count", 0) > 0 for s in stats.values())
    if any_sl:
        st.caption("🛡️ 緊急ロスカット発動履歴あり: 取得値から -5.0% を下回った営業日には強制損切りがシミュレーションされています。")
    else:
        st.caption("🔬 純粋シグナル推論モード: 緊急ロスカット(-5%強制損切り)の介入なし（各AI・ルールの自然な判断のみで手仕舞い）。")
    for k, s in stats.items():
        if s.get("error_note"):
            st.warning(f"⚠️ {label_map.get(k, k)}: {s['error_note']}")

    # 資産推移グラフ描画
    fig_bt = go.Figure()
    fig_bt.add_trace(go.Scatter(
        x=df_res.index, y=df_res["BH_Equity"],
        name="📌 Buy&Hold",
        line=dict(color="#94A3B8", width=1.5, dash="dot")
    ))

    for k in stats.keys():
        c_col = f"{k}_Equity"
        if c_col in df_res.columns:
            lbl = label_map.get(k, k)
            fig_bt.add_trace(go.Scatter(
                x=df_res.index, y=df_res[c_col],
                name=lbl,
                line=dict(color=color_map.get(k, "#888888"), width=2.5)
            ))

    fig_bt.add_hline(
        y=saved_cap, line_dash="dash", line_color="#6B7280",
        annotation_text=f"初期資本 {saved_cap:,.0f}円"
    )
    fig_bt.update_layout(
        height=420, xaxis_title="日付", yaxis_title="資産額(円)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#888888"), legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=20, b=10)
    )
    st.plotly_chart(fig_bt, use_container_width=True)

    # ── 損失要因・敗因分析 (XAI) ──────────────────────────────────
    ico_diag = "📉"
    ico_shld = "🛡️"
    ico_rev = "🔄"
    ico_ok = "⭕"
    ico_ng = "❌"
    ico_list = "📋"

    st.markdown(f"##### {ico_diag} なぜ収支がマイナスになったのか？ 損失トレード要因・敗因分析 (XAI: {ticker_name})")
    st.caption(
        "バックテストで損失が出たトレードについて、「エントリーした根拠（なぜ買ったか）」と"
        "「なぜ損失確定に至ったのか（手仕舞い理由・緊急ロスカット）」を個別トレードごとに追跡・可視化します。"
    )

    bt_engine_keys = list(stats.keys())
    bt_engine_labels = [label_map.get(k, k) for k in bt_engine_keys]
    loss_tabs = st.tabs(bt_engine_labels)

    for eng_k, l_tab in zip(bt_engine_keys, loss_tabs):
        s_data = stats[eng_k]
        l_trades = s_data.get("loss_trades", [])
        t_records = s_data.get("trade_records", [])
        g_loss = s_data.get("gross_loss", 0.0)
        sl_cnt = s_data.get("stop_loss_count", 0)
        sl_amt = s_data.get("stop_loss_amt", 0.0)
        sig_cnt = s_data.get("signal_loss_count", 0)
        sig_amt = s_data.get("signal_loss_amt", 0.0)
        tot_trades = s_data.get("trades", 0) // 2

        with l_tab:
            lc1, lc2, lc3, lc4 = st.columns(4)
            lc1.metric("総損失額 (確定損)", f"{g_loss:,.0f}円")
            lc2.metric("負けトレード数", f"{len(l_trades)}回", f"全{tot_trades}約定中")
            lc3.metric(ico_shld + " 緊急ロスカット(-5%)", f"{sl_cnt}回", f"損失計 {sl_amt:,.0f}円")
            lc4.metric(ico_rev + " シグナル手仕舞い損失", f"{sig_cnt}回", f"損失計 {sig_amt:,.0f}円")

            if not l_trades:
                if tot_trades > 0:
                    st.success("🎉 この検証期間中に完結した取引において、損失を出したトレードはありませんでした（勝率 100%）。")
                else:
                    st.info("ℹ️ この期間中に手仕舞い（売却）が完了したトレードはありません。")
            else:
                diag_c1, diag_c2 = st.columns(2)
                with diag_c1:
                    st.markdown(
                        f"""<div style="background-color:rgba(239, 68, 68, 0.08); border-left:4px solid #EF4444; padding:10px; border-radius:4px; margin-bottom:10px;">
                        <strong>{ico_shld} 緊急ロスカット発動: {sl_cnt}回 (損失計: {sl_amt:,.0f}円)</strong><br>
                        <span style="font-size:0.85em; color:#cbd5e1;">
                        <strong>発生理由:</strong> 買付後に株価がエントリー価格から -5.0% を割り込んだため、強制損切りを実行しました。<br>
                        <strong>分析:</strong> 急な地合い悪化や逆行に巻き込まれましたが、強制決済によってさらなる致命的な大暴落・資金破綻を確実に防ぎました。
                        </span>
                        </div>""",
                        unsafe_allow_html=True
                    )
                with diag_c2:
                    st.markdown(
                        f"""<div style="background-color:rgba(245, 158, 11, 0.08); border-left:4px solid #F59E0B; padding:10px; border-radius:4px; margin-bottom:10px;">
                        <strong>{ico_rev} シグナル転換による手仕舞い損失: {sig_cnt}回 (損失計: {sig_amt:,.0f}円)</strong><br>
                        <span style="font-size:0.85em; color:#cbd5e1;">
                        <strong>発生理由:</strong> -5%には達しなかったものの、エンジンの手仕舞いシグナル（テクニカル反落やマクロ警戒）が出たため売却しました。<br>
                        <strong>分析:</strong> 上昇モメンタムが想定通り持続せず反落したため、早期に見切りをつけて微減〜小幅マイナスで手仕舞いしました。
                        </span>
                        </div>""",
                        unsafe_allow_html=True
                    )

                st.markdown("##### ❌ 損失を出した個別トレード詳細")
                loss_rows = []
                for lt in l_trades:
                    cat = (ico_shld + " -5%緊急ロスカット") if lt.get("is_stop_loss") else (ico_rev + " シグナル手仕舞い")
                    loss_rows.append({
                        "買付日": lt.get("buy_date", "—"),
                        "売却日": lt.get("sell_date", "—"),
                        "株数": f"{lt.get('shares', 0)}株",
                        "買値": f"{lt.get('buy_price', 0.0):,.1f}円",
                        "売値": f"{lt.get('sell_price', 0.0):,.1f}円",
                        "損益額": f"{lt.get('pnl', 0.0):+,.0f}円",
                        "損益率": f"{lt.get('pnl_pct', 0.0):+.1f}%",
                        "損失分類": cat,
                        "買った理由 (エントリー根拠)": lt.get("buy_reason", ""),
                        "負けた理由・手仕舞い根拠 (敗因)": lt.get("sell_reason", ""),
                        "参考にしたニュース (RAG)": lt.get("rag_news_summary") or s_data.get("rag_news_summary", "—"),
                    })
                st.dataframe(pd.DataFrame(loss_rows), use_container_width=True)

            exp_label = ico_list + " " + label_map.get(eng_k, eng_k) + f" の全約定トレード一覧（全{len(t_records)}件）"
            with st.expander(exp_label):
                if t_records:
                    all_rows = []
                    for tr in t_records:
                        outcome = (ico_ok + " 利益") if tr.get("pnl", 0) > 0 else ((ico_ng + " 損失") if tr.get("pnl", 0) < 0 else "⚪ 分岐点")
                        all_rows.append({
                            "買付日": tr.get("buy_date", "—"),
                            "売却日": tr.get("sell_date", "—"),
                            "株数": f"{tr.get('shares', 0)}株",
                            "買値": f"{tr.get('buy_price', 0.0):,.1f}円",
                            "売値": f"{tr.get('sell_price', 0.0):,.1f}円",
                            "損益額": f"{tr.get('pnl', 0.0):+,.0f}円",
                            "損益率": f"{tr.get('pnl_pct', 0.0):+.1f}%",
                            "結果": outcome,
                            "買い根拠": tr.get("buy_reason", ""),
                            "売り根拠": tr.get("sell_reason", ""),
                            "参考にしたニュース (RAG)": tr.get("rag_news_summary") or s_data.get("rag_news_summary", "—"),
                        })
                    st.dataframe(pd.DataFrame(all_rows), use_container_width=True)
                else:
                    st.caption("この期間中に完結した取引はありません。")

            d_logs = s_data.get("decision_logs", [])
            rag_items = s_data.get("rag_news", [])
            with st.expander(f"📰 参考にしたニュース (RAG) と日次判断ログ（全{len(d_logs)}日）", expanded=False):
                if rag_items:
                    st.markdown("**参照された上位ニュース:**")
                    _render_rag_cards(rag_items)
                else:
                    st.caption(s_data.get("rag_news_summary", "ニュース参照なし"))
                if d_logs:
                    df_dlogs = pd.DataFrame([
                        {
                            "日付": dl.get("date", ""),
                            "判断": dl.get("action", "HOLD"),
                            "株価(円)": round(float(dl.get("price", 0.0)), 1),
                            "判断理由": dl.get("reason", ""),
                            "参考ニュース (RAG)": dl.get("rag_news_summary", "—"),
                        }
                        for dl in d_logs
                    ])
                    st.dataframe(df_dlogs, use_container_width=True, height=240)

# ==============================================================================
# 13. サイドバー
# ==============================================================================
with st.sidebar:
    st.markdown("### 🔬 設定パネル")
    st.caption("ローカルGPU (Ollama) vs クラウドAI vs ルール比較")

    st.divider()
    st.markdown("#### 🎯 1. 運用スタイル・エンジン")
    strategy_map = {"ハイブリッド (1〜3ヶ月)":"ハイブリッド","短期スイング (2〜10日)":"短期スイング","中長期バリュー (3〜12ヶ月)":"中長期バリュー"}
    strat_label = st.radio("投資スタイル", list(strategy_map.keys()), index=0)
    strategy = strategy_map[strat_label]

    st.caption("稼働エンジン（⚙️ Python は常時有効）")
    eng_ollama = st.toggle("🖥️ Ollama（ローカルGPU / 企業IR型）", value=True)
    eng_cloud = st.toggle("☁️ クラウドAI（Gemini等 / 大局マクロ型）", value=False)
    if eng_cloud:
        st.caption("↳ 大局マクロ型プロンプト・マクロニュースRAGを使用")

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        enable_risk_mgmt = st.toggle("🛡️ -5%損切り", value=False, help="ONにすると、買値から-5%下落した際に強制損切りします。OFFの場合は各AI・ルールの自然な判断のみで売買します。")
    with col_r2:
        auto_pilot = st.toggle("⚡ 自動売買", value=False, help="ONにすると指定間隔ごとに自動で巡回・売買します。")

    if auto_pilot:
        interval = st.selectbox(
            "巡回間隔",
            [300, 900, 1800, 3600],
            format_func=lambda x: {300:"5分（上位5銘柄）",900:"15分（上位15銘柄）",1800:"30分（全銘柄）",3600:"1時間（全銘柄）"}.get(x, f"{x}秒"),
            index=0,
        )
    else:
        interval = st.session_state.get("autopilot_interval", 300)
    st.session_state["autopilot_interval"] = interval

    st.divider()
    st.markdown("#### 🤖 2. AIモデル設定")
    installed = get_ollama_models()
    if installed:
        st.caption(f"🟢 Ollama 接続中（{len(installed)} モデル）")
        ollama_model = st.selectbox("Ollamaモデル", installed, index=0)
    else:
        st.caption("🔴 Ollama 未起動（`ollama serve` で起動）")
        ollama_model = st.text_input("Ollamaモデル名", "gemma4:12b")

    cloud_provider = st.selectbox("クラウドAIプロバイダ", ["Google Gemini API","OpenAI API"])

    # session_stateで永続保存（rerun後もキーが消えない）
    key_name = f"saved_apikey_{cloud_provider.replace(' ','_')}"
    source_name = f"saved_apikey_source_{cloud_provider.replace(' ','_')}"
    if key_name not in st.session_state:
        # .env ファイルおよび OS 環境変数からの初期値フォールバック
        env_val, env_src = _get_env_api_key(cloud_provider)
        st.session_state[key_name] = env_val
        st.session_state[source_name] = env_src

    api_key_typed = st.text_input(
        "API Key", type="password",
        value=st.session_state[key_name],
        placeholder="Gemini: AIza... / OpenAI: sk-...",
        key=f"apikey_input_{cloud_provider}",
        help="Google AI Studioで発行したAPIキーを入力するか、同フォルダの .env（GEMINI_API_KEY=...）に設定してください。前後の空白や改行は自動除去されます。"
    )
    clean_typed = _sanitize_api_key(api_key_typed)
    if clean_typed != st.session_state[key_name]:
        st.session_state[key_name] = clean_typed
        st.session_state[source_name] = "manual" if clean_typed else ""
    cloud_api_key = st.session_state[key_name]
    cloud_api_source = st.session_state.get(source_name, "")

    if "Gemini" in cloud_provider:
        gemini_avail = get_gemini_models(cloud_api_key)
        sel_model = st.selectbox(
            "Geminiモデル (Model ID)",
            gemini_avail,
            index=0,
            help="無料枠で安定利用可能な現行モデルを初期値にしています。一覧にないモデルは『直接手動入力』で自由に指定できます。"
        )
        if sel_model == "✏️ 直接手動入力...":
            cloud_model = st.text_input("モデルIDを直接入力", value=GEMINI_DEFAULT_MODELS[0], placeholder=f"例: {GEMINI_DEFAULT_MODELS[0]}").strip()
        else:
            cloud_model = sel_model
    else:
        cloud_model_options = ["gpt-4o-mini", "gpt-4o", "✏️ 直接手動入力..."]
        sel_model = st.selectbox("OpenAIモデル", cloud_model_options, index=0)
        if sel_model == "✏️ 直接手動入力...":
            cloud_model = st.text_input("モデルIDを直接入力", value="gpt-4o-mini").strip()
        else:
            cloud_model = sel_model

    if cloud_api_key:
        masked = cloud_api_key[:4] + "..." + cloud_api_key[-4:] if len(cloud_api_key) > 8 else "***"
        src_badge = {"env_file": " (.env読込)", "os_env": " (環境変数)"}.get(cloud_api_source, "")
        st.success(f"🔑 キー設定済み{src_badge}: `{masked}` ({len(cloud_api_key)}文字)")
        if st.button("🔌 API接続テスト", use_container_width=True, key="api_test"):
            with st.spinner(f"{cloud_provider} ({cloud_model}) 疎通テスト中..."):
                test_rag = "DB全件スコア: 55.0点 (中立) / テスト検証"
                tr = query_cloud(cloud_provider, cloud_api_key, "7203.T",
                                 3000.0, 2950.0, 48.0, test_rag, "ハイブリッド", model=cloud_model)
            if tr.get("status") == "ok":
                st.success(f"✅ 認証成功！ ({tr.get('action')} / 確信度 {tr.get('confidence',0)*100:.0f}%)")
            else:
                st.error(f"❌ 接続失敗: {tr.get('message','不明なエラー')}")
    else:
        st.caption("※ .env またはここにキーを設定すると有効化されます")

    st.divider()
    st.markdown("#### 🔍 3. 分析対象・詳細設定")
    ticker_input = st.text_input("個別分析する銘柄コード", "7203.T", help="タブ2の個別比較やタブ4のバックテストの初期銘柄になります。")
    with st.expander("🌐 監視銘柄・期間・リセット", expanded=False):
        watchlist_raw = st.text_area("監視銘柄 (カンマ区切り)", value=DEFAULT_WATCHLIST_RAW, height=110)
        watchlist = [t.strip().upper() for t in watchlist_raw.split(",") if t.strip()]
        st.caption(f"現在 **{len(watchlist)} 銘柄** を監視中")
        period_days = st.slider("分析・バックテスト期間 (日)", 30, 365, 120, 15)
        initial_cap = st.number_input("バックテスト初期資本 (円)", 100000, 10000000, 1000000, 100000)
        st.markdown("**🔄 ポートフォリオリセット**")
        rc1, rc2, rc3 = st.columns(3)
        if rc1.button("Python", use_container_width=True): reset_portfolio("python"); st.rerun()
        if rc2.button("Ollama", use_container_width=True): reset_portfolio("ollama"); st.rerun()
        if rc3.button("Cloud", use_container_width=True): reset_portfolio("cloud"); st.rerun()

# ==============================================================================
# 14. メインダッシュボード
# ==============================================================================
all_docs = get_all_docs_cached()
n_docs = len(all_docs)

st.markdown('<div class="main-title">🔬 3エンジン同時比較 自動取引研究システム</div>', unsafe_allow_html=True)
active_labels = ["⚙️Python"] + (["🖥️Ollama"] if eng_ollama else []) + (["☁️Cloud"] if eng_cloud else [])
risk_label = "🛡️-5%損切り ON" if enable_risk_mgmt else "🔬純粋シグナル検証"
st.markdown(
    f'<div class="sub-title">稼働: {" | ".join(active_labels)} ／ {strat_label} ／ {risk_label} ／ ニュースDB {n_docs}件 ／ {len(watchlist)}銘柄</div>',
    unsafe_allow_html=True
)

crit_map = {
    "ハイブリッド":("長期ファンダ×短期テクニカル","長期スコア≥52かつRSI<42かつ株価>SMA20","RSI>68 または 株価<SMA20","1〜3ヶ月"),
    "短期スイング":("テクニカル歪み反発狙い","RSI<35 (過売れ反発)","RSI>68 または -4%損切り","2〜10日"),
    "中長期バリュー":("DB長期スコア主体","長期スコア≥58かつ株価>SMA20かつRSI<55","SMA20から-6%下落","3〜12ヶ月"),
}
cr = crit_map[strategy]
with st.expander(f"📖 はじめての使い方 & 現在の戦略ルール（{strat_label}）", expanded=False):
    g1, g2 = st.columns([1.15, 1])
    with g1:
        st.markdown(
            "**各タブの役割（どこを見ればいいか）**\n"
            "- **💼 ポートフォリオ比較**: 3エンジン（各100万円スタート）の総資産・勝率・約定履歴を確認\n"
            "- **🔍 スキャン & 個別分析**: 監視銘柄の一括スキャン、1銘柄の3エンジン比較（XAI思考表示）と手動売買\n"
            "- **🔎 AIの仕組み**: Pythonの固定計算式と、Ollama／クラウドAIの役割・プロンプトの違いを確認\n"
            "- **📊 バックテスト**: 過去データを使って、待ち時間なしで3エンジンの勝敗をシミュレーション\n"
            "- **🗄️ ニュース & ベクトルDB**: 蓄積ニュースの管理・重複削除と、ベクトル検索（RAG）のテスト"
        )
    with g2:
        st.markdown(
            f"**[{strat_label}] の基準（Python固定ルール）**\n"
            f"- **戦略**: {cr[0]}\n"
            f"- **エントリー**: {cr[1]}\n"
            f"- **イグジット**: {cr[2]}\n"
            f"- **想定保有期間**: {cr[3]}"
        )

if auto_pilot:
    st.markdown(f'<div class="pilot-box">⚡ <strong>自律運用中</strong>: {interval}秒ごとに {" / ".join(active_labels)} が独立ポートフォリオで同時自動売買。</div>', unsafe_allow_html=True)

tab_portfolio, tab_scan, tab_transparency, tab_bt, tab_news = st.tabs([
    "💼 ポートフォリオ比較",
    "🔍 スキャン & 個別分析",
    "🔎 AIの仕組み",
    "📊 バックテスト",
    "🗄️ ニュース & ベクトルDB",
])

# ------------------------------------------------------------------------------
# タブ1: ポートフォリオ
# ------------------------------------------------------------------------------
with tab_portfolio:
    st.subheader("💼 エンジン別独立ポートフォリオ（各初期資本100万円）")

    st.info(_get_market_status_message(), icon="ℹ️")

    # ── 3社運用パフォーマンス比較スコアボード ────────────────────────────────
    st.markdown("#### 📊 3社運用パフォーマンス比較スコアボード")
    m_py = calculate_portfolio_metrics("python")
    m_ol = calculate_portfolio_metrics("ollama")
    m_cl = calculate_portfolio_metrics("cloud")

    score_rows = [
        {
            "エンジン": "⚙️ Python (純テクニカル)",
            "評価資産": f"{m_py['equity']:,.0f}円",
            "累積リターン": f"{m_py['return_pct']:+.2f}%",
            "勝率 (Win Rate)": f"{m_py['win_rate']:.1f}%",
            "プロフィットファクター (PF)": f"{m_py['profit_factor']:.2f}" if m_py['profit_factor'] < 90 else "∞ (無敗)",
            "最大ドローダウン (MDD)": f"{m_py['max_drawdown']:.2f}%",
            "決済取引数": f"{m_py['completed_trades']} 回",
            "ステータス": "常時有効"
        },
        {
            "エンジン": f"🖥️ Ollama ({ollama_model})",
            "評価資産": f"{m_ol['equity']:,.0f}円" if eng_ollama else "—",
            "累積リターン": f"{m_ol['return_pct']:+.2f}%" if eng_ollama else "—",
            "勝率 (Win Rate)": f"{m_ol['win_rate']:.1f}%" if eng_ollama else "—",
            "プロフィットファクター (PF)": (f"{m_ol['profit_factor']:.2f}" if m_ol['profit_factor'] < 90 else "∞") if eng_ollama else "—",
            "最大ドローダウン (MDD)": f"{m_ol['max_drawdown']:.2f}%" if eng_ollama else "—",
            "決済取引数": f"{m_ol['completed_trades']} 回" if eng_ollama else "—",
            "ステータス": "稼働中 (企業IR型)" if eng_ollama else "無効"
        },
        {
            "エンジン": f"☁️ {cloud_provider}",
            "評価資産": f"{m_cl['equity']:,.0f}円" if eng_cloud else "—",
            "累積リターン": f"{m_cl['return_pct']:+.2f}%" if eng_cloud else "—",
            "勝率 (Win Rate)": f"{m_cl['win_rate']:.1f}%" if eng_cloud else "—",
            "プロフィットファクター (PF)": (f"{m_cl['profit_factor']:.2f}" if m_cl['profit_factor'] < 90 else "∞") if eng_cloud else "—",
            "最大ドローダウン (MDD)": f"{m_cl['max_drawdown']:.2f}%" if eng_cloud else "—",
            "決済取引数": f"{m_cl['completed_trades']} 回" if eng_cloud else "—",
            "ステータス": "稼働中 (大局マクロ型)" if eng_cloud else "無効"
        }
    ]
    st.dataframe(pd.DataFrame(score_rows).set_index("エンジン"), use_container_width=True)

    py_cash, py_pos, py_total = get_portfolio_status("python")
    ol_cash, ol_pos, ol_total = get_portfolio_status("ollama")
    cl_cash, cl_pos, cl_total = get_portfolio_status("cloud")

    mc1, mc2, mc3 = st.columns(3)
    for col, eng_k, label, total, pos_list, active in [
        (mc1,"python","⚙️ Python",py_total,py_pos,True),
        (mc2,"ollama","🖥️ Ollama",ol_total,ol_pos,eng_ollama),
        (mc3,"cloud","☁️ Cloud",cl_total,cl_pos,eng_cloud),
    ]:
        with col:
            pl = total - 1000000.0
            suffix = f" ({pl/1000000*100:+.2f}%)" if active else "（無効）"
            st.metric(label, f"{total:,.0f} 円" if active else "—", f"{pl:+,.0f}円{suffix}" if active else "サイドバーで有効化")
            if active and pos_list:
                st.dataframe(pd.DataFrame(pos_list)[["ticker","shares","pl_val","pl_pct"]].rename(columns={"ticker":"銘柄","shares":"株数","pl_val":"損益(円)","pl_pct":"損益%"}),
                             use_container_width=True, height=120)
            elif active:
                st.caption("保有なし")

    st.markdown("#### 📈 ポートフォリオ資産推移")
    tab_g1, tab_g2 = st.tabs(["💰 推定総資産推移 (現金 ＋ 保有株式)", "💵 手元現金残高推移 (買付余力キャッシュ)"])

    conn_g = get_db()
    with tab_g1:
        fig_total = go.Figure()
        for eng_k, color, label, is_act in [("python","#F59E0B","⚙️ Python",True),("ollama","#10B981","🖥️ Ollama",eng_ollama),("cloud","#3B82F6","☁️ Cloud",eng_cloud)]:
            if not is_act: continue
            df_t = pd.read_sql_query(f"SELECT timestamp,ticker,action,shares,price,total_amount FROM trade_history_{eng_k} ORDER BY id ASC;", conn_g)
            cash_now, pos_now, eq_now = get_portfolio_status(eng_k)
            rows_eq = _build_portfolio_equity_history(df_t, eq_now, initial_capital=1000000.0)
            df_eq_cv = pd.DataFrame(rows_eq)
            fig_total.add_trace(go.Scatter(x=df_eq_cv["time"], y=df_eq_cv["equity"], mode="lines+markers", name=label, line=dict(color=color, width=2)))
        fig_total.add_hline(y=1000000, line_dash="dash", line_color="#6B7280", annotation_text="初期100万円")
        fig_total.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#888888"), legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(l=5,r=5,t=15,b=5))
        st.plotly_chart(fig_total, use_container_width=True)
        st.caption("💡 **総資産推移の見方**: 現金だけでなく「購入して保有している株式の価値」も含めたトータル資産の推移です。株を買っても総資産は減らず、株価の変動や決済損益によって上下します。")

    with tab_g2:
        fig_eq = go.Figure()
        for eng_k, color, label, is_act in [("python","#F59E0B","⚙️ Python",True),("ollama","#10B981","🖥️ Ollama",eng_ollama),("cloud","#3B82F6","☁️ Cloud",eng_cloud)]:
            if not is_act: continue
            df_t = pd.read_sql_query(f"SELECT timestamp,action,total_amount FROM trade_history_{eng_k} ORDER BY id ASC;", conn_g)
            if not df_t.empty:
                bal = 1000000.0; rows = []
                for _, r in df_t.iterrows():
                    bal += r["total_amount"] if r["action"]=="SELL" else -r["total_amount"]
                    rows.append({"time":r["timestamp"][:16],"equity":bal})
                cv = pd.DataFrame(rows)
                fig_eq.add_trace(go.Scatter(x=cv["time"], y=cv["equity"], mode="lines+markers", name=label, line=dict(color=color,width=2)))
        fig_eq.add_hline(y=1000000, line_dash="dash", line_color="#6B7280", annotation_text="初期100万円")
        fig_eq.update_layout(height=280,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#888888"),legend=dict(bgcolor="rgba(0,0,0,0)"),margin=dict(l=5,r=5,t=15,b=5))
        st.plotly_chart(fig_eq, use_container_width=True)
        st.caption("ℹ️ **手元現金残高の見方**: 買付可能なフリーキャッシュの推移です。株を買うと資金が株式に振り替わるため一時的に急減（底を這う状態）し、株を売却すると現金に戻って上昇します。")
    conn_g.close()

    st.markdown("#### 📝 約定履歴（全エンジン合計 最新30件）")
    conn_h = get_db()
    all_trades = []
    for ek, el in [("python","⚙️Python"),("ollama","🖥️Ollama"),("cloud","☁️Cloud")]:
        df_th = pd.read_sql_query(f"SELECT timestamp,ticker,action,shares,price,reason FROM trade_history_{ek} ORDER BY id DESC LIMIT 10;", conn_h)
        if not df_th.empty:
            df_th.insert(0,"エンジン",el); all_trades.append(df_th)
    conn_h.close()
    if all_trades:
        df_all = pd.concat(all_trades).sort_values("timestamp", ascending=False).head(30)
        df_all_show = df_all.rename(columns={
            "timestamp": "約定日時",
            "ticker": "銘柄",
            "action": "売買",
            "shares": "株数",
            "price": "単価(円)",
            "reason": "取引判断・根拠 (XAI)"
        })
        st.dataframe(df_all_show, use_container_width=True, height=220)
        st.caption("💡 取引判断・根拠欄には、エントリー根拠（テクニカル/IR/マクロ分析）および手仕舞い・緊急ロスカット(-5%強制損切り)の理由が記録されています。")
    else:
        st.caption("取引履歴なし。自律運用を開始すると蓄積されます。")

# ------------------------------------------------------------------------------
# タブ2: スキャン & 個別分析
# ------------------------------------------------------------------------------
with tab_scan:
    st.subheader("🔍 銘柄スキャン & 手動実行")
    c1, c2, c3 = st.columns(3)
    if c1.button("🔄 全銘柄スキャン（Python）", use_container_width=True, help="監視銘柄全体の最新RSI・SMAを計算してランキング表示します"):
        with st.spinner("スキャン中..."):
            st.session_state.df_scan = scan_stocks_python(watchlist, strategy, all_docs)
        st.rerun()
    if c2.button("▶ 有効エンジンで手動売買実行", type="primary", use_container_width=True, help="有効なエンジン（Python / Ollama / Cloud）で即座に1回売買判定を実行します"):
        with st.spinner("3エンジン実行中..."):
            sp = st.empty()
            logs, _, _, _ = run_all_engines_autopilot(
                watchlist, strategy, all_docs, eng_ollama, ollama_model,
                eng_cloud, cloud_provider, cloud_api_key,
                status_ph=sp, interval=interval, cloud_model=cloud_model,
                enable_risk_mgmt=enable_risk_mgmt
            )
            sp.empty()
        for l in logs:
            if l.startswith("⚠️"):
                st.warning(l)
            else:
                st.success(l)
        if not logs:
            st.info("新規売買なし。")
        st.session_state["last_manual_logs"] = logs
        st.rerun()
    if c3.button("📰 ニュース収集後スキャン", use_container_width=True, help="最新ニュースをDBへ収集してから監視銘柄をスキャンします"):
        with st.spinner("収集→スキャン中..."):
            cnt = scrape_market_news(watchlist)
            all_docs_new = get_all_docs_cached()
            st.session_state.df_scan = scan_stocks_python(watchlist, strategy, all_docs_new)
        st.rerun()

    if st.session_state.get("last_manual_logs"):
        with st.expander("📋 直近の手動売買ログ・警告", expanded=True):
            for l in st.session_state["last_manual_logs"]:
                if l.startswith("⚠️"):
                    st.warning(l)
                else:
                    st.success(l)

    df_show = st.session_state.get("df_scan")
    if df_show is not None and not df_show.empty:
        st.dataframe(df_show[["ticker","market","price","chg_pct","rsi","sma_diff","py_action","py_score","py_reason"]].rename(
            columns={"ticker":"銘柄","market":"市場","price":"現在値","chg_pct":"前日比%","rsi":"RSI","sma_diff":"SMA乖離%","py_action":"Python判断","py_score":"テクニカル得点","py_reason":"根拠"}),
            use_container_width=True, height=320)

    # 個別3者比較
    st.divider()
    st.subheader(f"🤖 個別銘柄 3者リアルタイム比較: {ticker_input}")
    df_ind, _ = fetch_stock_data(ticker_input, days=period_days)
    if df_ind is not None and not df_ind.empty:
        rag_ol_str, top_ol_docs = get_rag_context_ollama(ticker_input, all_docs, top_k=4)
        rag_cl_str, top_cl_docs = get_rag_context_cloud(ticker_input, all_docs, top_k=4)
        rag_all_str, top_all_docs, lt_sum, lt_score = get_rag_context(ticker_input, all_docs, top_k=4)

        lat = df_ind.iloc[-1]
        lp = float(lat["Close"]); ls = float(lat["SMA20"]) if pd.notna(lat["SMA20"]) else lp; lr = float(lat["RSI"]) if pd.notna(lat["RSI"]) else 50.0

        fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.07)
        fig2.add_trace(go.Candlestick(x=df_ind.index, open=df_ind["Open"], high=df_ind["High"], low=df_ind["Low"], close=df_ind["Close"], name="株価"), row=1, col=1)
        fig2.add_trace(go.Scatter(x=df_ind.index, y=df_ind["SMA20"], name="SMA20", line=dict(color="#F59E0B")), row=1, col=1)
        fig2.add_trace(go.Scatter(x=df_ind.index, y=df_ind["RSI"], name="RSI", line=dict(color="#3B82F6")), row=2, col=1)
        fig2.add_hline(y=70, line_dash="dash", line_color="#EF4444", row=2, col=1)
        fig2.add_hline(y=30, line_dash="dash", line_color="#10B981", row=2, col=1)
        fig2.update_layout(height=340, margin=dict(l=5, r=5, t=15, b=5), xaxis_rangeslider_visible=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#888888"), legend=dict(bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig2, use_container_width=True)

        with st.expander("📚 AIが判断に参照するニュース（ベクトル検索 RAG結果）", expanded=False):
            rt_ol, rt_cl, rt_all = st.tabs(["🖥️ Ollama用 (企業IR/適時開示)", "☁️ クラウド用 (大局マクロ/世界情勢)", "🌐 DB全体検索"])
            with rt_ol:
                st.caption("対象企業の一次IR（PR TIMES等）や個別ニュースを優先抽出")
                _render_rag_cards(top_ol_docs)
            with rt_cl:
                st.caption("NHK経済、Yahoo!ビジネス、日米市況、為替・金利・世界情勢を優先抽出")
                _render_rag_cards(top_cl_docs)
            with rt_all:
                st.markdown(f'<div class="longterm-box">{lt_sum}</div>', unsafe_allow_html=True)
                _render_rag_cards(top_all_docs)

        if st.button("🚀 3者一括リアルタイム比較 (XAI 思考プロセス付き)", type="primary", use_container_width=True, key="cmp_btn"):
            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown("**⚙️ Pythonプログラム（純テクニカル）**")
                st.caption("ニュース文章は一切見ない。RSI/SMAの数値計算のみ。")
                p_res = query_python(lp, ls, lr, strategy=strategy)
                render_xai_result(p_res, "Python", "#F59E0B")
            with r2:
                st.markdown(f"**🖥️ Ollama ({ollama_model})（企業IR・ミクロ型）**")
                st.caption("個別企業のIR適時開示・事業発表を読んで自然言語推論。")
                with st.spinner("GPU推論中... (5〜20秒)"):
                    l_res = query_ollama(ollama_model, ticker_input, lp, ls, lr, rag_ol_str, strategy)
                render_xai_result(l_res, "Ollama", "#10B981")
            with r3:
                st.markdown(f"**☁️ {cloud_provider} ({cloud_model})（大局マクロ型）**")
                st.caption("NHK・ロイター等の世界情勢・為替・金利からマクロ波及効果を推論。")
                if cloud_api_key.strip():
                    with st.spinner(f"クラウド推論中 ({cloud_model})..."):
                        c_res = query_cloud(cloud_provider, cloud_api_key, ticker_input, lp, ls, lr, rag_cl_str, strategy, model=cloud_model)
                    render_xai_result(c_res, cloud_provider, "#3B82F6")
                else:
                    st.info("サイドバーでAPIキーを入力するとクラウドAI比較が有効になります。")

# ------------------------------------------------------------------------------
# タブ3: 仕組みの透明化
# ------------------------------------------------------------------------------
with tab_transparency:
    st.subheader("🔎 各エンジンの仕組みの透明化（役割の純化とエージェント化）")

    t_py, t_llm, t_prompt = st.tabs(["⚙️ Pythonの純テクニカルルール", "🧠 3エンジンの役割・個性比較", "📄 エージェント別プロンプト"])

    with t_py:
        st.markdown("### ⚙️ Pythonプログラムの完全なルール定義（ニュース完全不参照・純化版）")
        st.markdown("""
        <div class="research-box">
        <strong>純化された設計方針:</strong><br>
        PythonはニュースDB・自然言語・感情スコアを<strong>一切参照しません</strong>。<br>
        RSI(14)、SMA20、移動平均乖離率の数値計算式のみで判定する<strong>完全決定論的対照群</strong>です。<br>
        市場環境が変わっても同じ株価数値を入力すれば<strong>ミリ秒で100%同じ判定</strong>を返します。<br>
        これにより、LLMの自然言語推論がどれだけの付加価値を生んでいるかを明確に比較検証できます。
        </div>
        """, unsafe_allow_html=True)
        for strat_key, rules in PYTHON_RULES.items():
            with st.expander(f"📋 {strat_key} の詳細ルール", expanded=(strat_key == strategy)):
                st.markdown(f"**戦略方針:** {rules['description']}")
                st.markdown("**🟢 BUY条件（全て満たす必要あり）:**")
                for cond in rules["buy_conditions"]: st.markdown(f"  - `{cond}`")
                st.markdown("**🔴 SELL条件（いずれか一つで発動）:**")
                for cond in rules["sell_conditions"]: st.markdown(f"  - `{cond}`")
                st.markdown(f"**⚖️ スコア計算:** {rules['blend']}")

    with t_llm:
        st.markdown("### 🧠 3エンジンの役割・専門性と個性の比較（自律エージェント化）")
        risk_status_txt = "-5% 強制損切り (ON)" if enable_risk_mgmt else "OFF（純粋シグナル検証）"
        comp_data = {
            "比較項目": [
                "特化役割・ペルソナ",
                "主な着眼点",
                "参照するニュース情報源 (RAG)",
                "判断ロジック",
                "同じ入力を与えた場合",
                "透明性・説明可能性 (XAI)",
                "推論速度",
                "リスク管理 (ロスカット)"
            ],
            "⚙️ Python (純テクニカル)": [
                "純粋チャート・計算式専門",
                "RSI(14)水準、SMA20乖離率",
                "なし（ニュースDBは完全不参照）",
                "固定条件式（if-else）によるスコア加算",
                "100%同じ結果（完全再現性）",
                "完全透明（コードがそのまま理由）",
                "瞬時（1ミリ秒以下）",
                risk_status_txt
            ],
            "🖥️ Ollama (ローカルLLM)": [
                "企業分析・ミクロアナリスト",
                "足元のIR適時開示、新製品、業務提携",
                "PR TIMES(公式一次IR)、個別企業ニュース",
                "自然言語理解（一次情報の事業インパクト）",
                "毎回微妙に変化（確率的推論）",
                "4ステップ思考プロセス（LLM生成理由）",
                "約5〜15秒 / 銘柄",
                risk_status_txt
            ],
            "☁️ クラウドAI (Gemini等)": [
                "大局マクロ・トップダウン戦略家",
                "金融政策、為替(円安/円高)、金利、景況感",
                "NHK経済、Yahoo!ビジネス、日米市況",
                "大局観・世界情勢からのマクロ波及効果",
                "毎回微妙に変化（確率的推論）",
                "4ステップ思考プロセス（LLM生成理由）",
                "約1〜3秒 / 銘柄",
                risk_status_txt
            ]
        }
        st.dataframe(pd.DataFrame(comp_data).set_index("比較項目"), use_container_width=True, height=330)

    with t_prompt:
        st.markdown("### 📄 エージェント別プロンプト（Ollama用 vs クラウドAI用）")
        st.markdown("""
        <div class="research-box">
        <strong>エージェント別の個性付け:</strong><br>
        Ollamaには<strong>「企業分析・ミクロアナリスト」</strong>としての役割と一次IR開示ニュースを与え、<br>
        クラウドAIには<strong>「大局マクロ・トップダウン戦略アナリスト」</strong>としての役割とNHK・マクロニュースを与えています。
        </div>
        """, unsafe_allow_html=True)

        pr_col1, pr_col2 = st.columns(2)
        with pr_col1:
            st.markdown("**🖥️ Ollama用プロンプトの構成例 (企業IR特化):**")
            sample_ol_rag = "【Ollama特化: 企業IR・個別材料RAG (対象: 7203.T)】\n・[PR TIMES(公式IR)] 次世代EV向け全固体電池の実証プラント稼働を発表\n・[yfinance] 北米ハイブリッド車需要急増により第2四半期営業利益が市場予想を上振れ"
            ol_prompt_sample = get_llm_prompt("7203.T", 3200.0, 3100.0, 48.5, sample_ol_rag, strategy, engine_type="ollama")
            st.markdown(f'<div class="prompt-box">{ol_prompt_sample}</div>', unsafe_allow_html=True)

        with pr_col2:
            st.markdown("**☁️ クラウドAI用プロンプトの構成例 (大局マクロ特化):**")
            sample_cl_rag = "【クラウドAI特化: マクロ経済・世界情勢RAG (関連銘柄: 7203.T)】\n・[NHK経済] 日銀、金融政策決定会合で利上げ見送り、為替は1ドル155円台の円安基調\n・[Yahoo!ニュース] 米連邦準備制度理事会(FRB)が追加利下げを慎重姿勢に転換"
            cl_prompt_sample = get_llm_prompt("7203.T", 3200.0, 3100.0, 48.5, sample_cl_rag, strategy, engine_type="cloud")
            st.markdown(f'<div class="prompt-box">{cl_prompt_sample}</div>', unsafe_allow_html=True)
        if "last_ollama_raw" in st.session_state:
            st.markdown("**↓ Ollamaの生レスポンス:**")
            st.code(st.session_state["last_ollama_raw"], language="json")

# ------------------------------------------------------------------------------
# タブ4: バックテスト（複数銘柄マルチセレクト対応）
# ------------------------------------------------------------------------------
with tab_bt:
    st.subheader(f"📊 バックテスト比較: {strat_label} / {period_days}日間")

    saved_runs = list_saved_backtest_runs(limit=30)
    with st.expander(f"💾 保存済みバックテスト履歴を復元・閲覧（{len(saved_runs)}件）", expanded=False):
        if saved_runs:
            status_icons = {"completed": "✅ 完了", "running": "⏸️ 途中保存", "partial": "⚠️ 一部完了", "failed": "❌ 失敗"}
            run_labels = {}
            for sr in saved_runs:
                st_txt = status_icons.get(sr["status"], sr["status"])
                tks_txt = ", ".join(sr["completed_tickers"][:4])
                if len(sr["completed_tickers"]) > 4:
                    tks_txt += f" 他{len(sr['completed_tickers'])-4}件"
                run_labels[sr["id"]] = (
                    f"#{sr['id']} [{st_txt}] {sr['updated_at']} | "
                    f"{sr['strategy_label']} ({sr['mode_label']}) | "
                    f"{len(sr['completed_tickers'])}銘柄 ({tks_txt})"
                )
            rc_sel, rc_btn = st.columns([3, 1])
            with rc_sel:
                sel_run_id = st.selectbox(
                    "復元するバックテスト履歴",
                    options=[sr["id"] for sr in saved_runs],
                    format_func=lambda rid: run_labels.get(rid, f"#{rid}"),
                    key="restore_bt_run_id",
                )
            with rc_btn:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                if st.button("📂 この履歴を復元して表示", use_container_width=True, key="restore_bt_btn"):
                    restored = load_backtest_run(sel_run_id)
                    if restored:
                        st.session_state["bt_result"] = restored
                        st.rerun()
                    else:
                        st.error("履歴データの読み込みに失敗しました。")
        else:
            st.caption("保存済みのバックテスト履歴はまだありません。バックテストを実行すると自動保存されます。")

    # 銘柄選択（マルチセレクト対応 & プリセットボタン）
    available_tickers = list(dict.fromkeys(([ticker_input] if ticker_input else []) + watchlist))
    if "bt_tickers_val" not in st.session_state:
        st.session_state["bt_tickers_val"] = [ticker_input] if ticker_input in available_tickers else [available_tickers[0]]

    pcol1, pcol2, pcol3, _ = st.columns([1.2, 1.4, 1.4, 2.0])
    if pcol1.button("📌 選択銘柄のみ", use_container_width=True):
        st.session_state["bt_tickers_val"] = [ticker_input] if ticker_input in available_tickers else [available_tickers[0]]
        st.rerun()
    if pcol2.button("🏢 主要3銘柄 (トヨタ/ソニー/SBG)", use_container_width=True):
        st.session_state["bt_tickers_val"] = [t for t in ["7203.T", "6758.T", "9984.T"] if t in available_tickers]
        st.rerun()
    if pcol3.button("🌐 全監視銘柄を一括選択", use_container_width=True):
        st.session_state["bt_tickers_val"] = available_tickers
        st.rerun()

    current_defaults = [t for t in st.session_state["bt_tickers_val"] if t in available_tickers]
    if not current_defaults and available_tickers:
        current_defaults = [available_tickers[0]]

    selected_bt_tickers = st.multiselect(
        "🎯 バックテスト対象銘柄（複数選択で一括検証・横断比較）",
        options=available_tickers,
        default=current_defaults,
        help="複数の銘柄を選択すると、全銘柄を一括シミュレーションし、銘柄間比較ランキングや個別の詳細・損失分析を同時に確認できます。"
    )

    num_selected = len(selected_bt_tickers)

    # 方式選択
    b_col1, b_col2 = st.columns([2, 1])
    with b_col1:
        bt_mode = st.radio(
            "バックテスト推論方式",
            ["⚡ 高速ルール近似（複数銘柄の高速一括シミュレーション推奨・即時完了）",
             "🤖 実機AI直接推論（当時計算していたらどう判断したかを本物のモデルで直接推論）"],
            index=0 if num_selected > 1 else 1,
            help="複数銘柄を一括検証する場合は『高速ルール近似』がおすすめです（数秒で全銘柄の検証が完了します）。実機AI推論では銘柄数×日数分のAPI/GPU推論を行います。"
        )
        use_real = bt_mode.startswith("🤖")
    with b_col2:
        st.markdown("**対象検証の規模:**")
        st.caption(f"・対象銘柄数: **{num_selected} 銘柄**\n・対象営業日数: **約{period_days} 日間**\n・初期資本: **{initial_cap:,.0f} 円/銘柄**")

    # 予想時間の事前計算
    active_engs = ["⚙️Python"]
    per_day_sec = 0.01
    if use_real:
        if eng_cloud and cloud_api_key.strip():
            active_engs.append(f"☁️{cloud_provider}({cloud_model})")
            per_day_sec += 1.5
        if eng_ollama:
            active_engs.append(f"🖥️Ollama({ollama_model})")
            per_day_sec += 7.5
    est_sec = max(1.0, per_day_sec * period_days * max(1, num_selected))

    if use_real:
        st.markdown(
            f'<div style="background:rgba(59,130,246,0.1);border-left:4px solid #3B82F6;padding:.6rem 1rem;border-radius:4px;margin-bottom:1rem;">'
            f'⏱️ <strong>実機推論の予想所要時間: 約 {int(est_sec)} 秒</strong> ({int(est_sec//60)}分{int(est_sec%60)}秒)<br>'
            f'<span style="font-size:0.85rem;color:#888;">対象: {num_selected}銘柄 × {period_days}日 ／ 稼働: {" + ".join(active_engs)}<br>'
            f'💡 銘柄数が多い場合は『⚡ 高速ルール近似』を選択すると数秒で一括計算できます。</span>'
            f'</div>',
            unsafe_allow_html=True
        )
    else:
        st.caption(f"⚡ 高速ルール近似モード: {num_selected}銘柄を一括シミュレーション（数秒で完了します）。")

    # ── バックテスト結果のセッション永続化 ──
    if "bt_result" not in st.session_state:
        st.session_state["bt_result"] = None

    col_b1, col_b2 = st.columns([3, 1])
    with col_b1:
        start_bt = st.button("▶ バックテストを開始", type="primary", use_container_width=True)
    with col_b2:
        if st.session_state["bt_result"] is not None:
            if st.button("🗑️ 結果をクリア", use_container_width=True):
                st.session_state["bt_result"] = None
                st.rerun()

    if start_bt:
        if not selected_bt_tickers:
            st.warning("⚠️ 銘柄を1つ以上選択してください。")
        else:
            p_bar = st.progress(0)
            p_txt = st.empty()
            st.info("⏳ バックテストを実行中です。1銘柄（または5営業日）ごとに自動保存されるため、途中で止まっても完了分は履歴から復元できます。")

            mode_label = "実機AI" if use_real else "高速ルール近似"
            run_id, run_key, run_ts = create_backtest_run(
                target_tickers=selected_bt_tickers,
                strategy_label=strat_label,
                mode_label=mode_label,
                period_days=period_days,
                initial_cap=float(initial_cap),
                ollama_model=ollama_model,
                cloud_provider=cloud_provider,
                cloud_model=cloud_model,
            )

            results_by_ticker = {}
            skipped_tickers = []
            total_tks = len(selected_bt_tickers)
            run_error = ""

            def _build_btr_dict(res_map: dict, st_val: str = "running", exp_path: str = "") -> dict:
                t_list = list(res_map.keys())
                first_k = t_list[0] if t_list else ""
                first_d = res_map.get(first_k, {"df_res": pd.DataFrame(), "stats": {}, "n_days": 0})
                return {
                    "run_id": run_id,
                    "run_key": run_key,
                    "status": st_val,
                    "export_json_path": exp_path,
                    "is_multi": len(res_map) > 1,
                    "results_by_ticker": res_map,
                    "tickers": t_list,
                    "strategy_label": strat_label,
                    "mode_label": mode_label,
                    "period_days": period_days,
                    "initial_cap": initial_cap,
                    "ollama_model": ollama_model,
                    "cloud_provider": cloud_provider,
                    "cloud_model": cloud_model,
                    "df_res": first_d["df_res"],
                    "stats": first_d["stats"],
                    "ticker": first_k,
                    "n_days": first_d["n_days"],
                }

            try:
                for t_idx, tk in enumerate(selected_bt_tickers):
                    p_txt.markdown(f"⏳ **検証中:** {tk} ({t_idx+1}/{total_tks}銘柄) — 過去{period_days}日のデータを取得中...")
                    df_tk_data, err_tk = fetch_stock_data(tk, days=period_days)
                    if df_tk_data is None or df_tk_data.empty:
                        st.warning(f"⚠️ {tk} の株価データ取得をスキップしました: {err_tk}")
                        skipped_tickers.append(tk)
                        continue

                    _, _, lt_sc = get_longterm_sentiment(tk, all_docs)
                    sub_p_bar = p_bar if total_tks == 1 else None
                    sub_p_txt = p_txt if total_tks == 1 else None

                    def _on_step_checkpoint(part_df, part_stats, _tk=tk, _n_days=len(df_tk_data)):
                        temp_map = dict(results_by_ticker)
                        temp_map[_tk] = {"df_res": part_df, "stats": part_stats, "n_days": _n_days}
                        save_backtest_progress(
                            run_id, run_key, "running",
                            _build_btr_dict(temp_map, "running"),
                            run_ts=run_ts, export_json=True,
                        )

                    df_res_tk, stats_tk, bt_err_tk = run_triple_backtest(
                        df_tk_data, ticker=tk, all_docs=all_docs,
                        lt_score=lt_sc, initial_capital=float(initial_cap), strategy=strategy,
                        use_real_ai=use_real,
                        ollama_enabled=eng_ollama, ollama_model=ollama_model,
                        cloud_enabled=eng_cloud, cloud_provider=cloud_provider,
                        cloud_api_key=cloud_api_key, cloud_model=cloud_model,
                        progress_bar=sub_p_bar, status_text=sub_p_txt,
                        enable_stop_loss=enable_risk_mgmt,
                        on_checkpoint=_on_step_checkpoint,
                    )

                    if not bt_err_tk and df_res_tk is not None:
                        results_by_ticker[tk] = {
                            "df_res": df_res_tk,
                            "stats": stats_tk,
                            "n_days": len(df_tk_data)
                        }
                        # 1銘柄完了ごとにDBとJSONへ逐次保存
                        save_backtest_progress(
                            run_id, run_key, "running",
                            _build_btr_dict(results_by_ticker, "running"),
                            run_ts=run_ts, export_json=True,
                        )
                    else:
                        skipped_tickers.append(tk)

                    p_bar.progress((t_idx + 1) / total_tks)
            except Exception as exc:
                run_error = str(exc)

            p_bar.empty()
            p_txt.empty()

            if not results_by_ticker:
                save_backtest_progress(
                    run_id, run_key, "failed",
                    _build_btr_dict({}, "failed"),
                    run_ts=run_ts, error_message=run_error or "有効なデータなし", export_json=False,
                )
                st.error(f"❌ 有効なバックテスト結果が得られませんでした。{run_error}")
            else:
                final_status = "partial" if (run_error or skipped_tickers) else "completed"
                export_path = save_backtest_progress(
                    run_id, run_key, final_status,
                    _build_btr_dict(results_by_ticker, final_status),
                    run_ts=run_ts, error_message=run_error, export_json=True,
                )
                st.session_state["bt_result"] = _build_btr_dict(results_by_ticker, final_status, export_path)
                st.rerun()

    # ── 結果の描画（session_stateに結果が存在する限り永続表示） ─────────
    if st.session_state.get("bt_result") is not None:
        btr = st.session_state["bt_result"]
        saved_cap = btr["initial_cap"]

        label_map = {
            "Python": "⚙️ Python (純テクニカル)",
            "Ollama": f"🖥️ Ollama ({btr['ollama_model']}) [企業IR実機]",
            "Cloud": f"☁️ {btr['cloud_provider']} ({btr['cloud_model']}) [マクロ実機]",
            "Ollama代理": "🖥️ Ollama代理 [近似]",
            "クラウドAI代理": "☁️ クラウドAI代理 [近似]"
        }
        color_map = {
            "Python": "#F59E0B",
            "Ollama": "#10B981",
            "Cloud": "#3B82F6",
            "Ollama代理": "#10B981",
            "クラウドAI代理": "#3B82F6"
        }

        tks = btr.get("tickers", [btr.get("ticker", "不明")])
        res_by_tk = btr.get("results_by_ticker", {tks[0]: {"df_res": btr.get("df_res"), "stats": btr.get("stats"), "n_days": btr.get("n_days", 0)}})

        # 一括ZIPダウンロード & 保存ステータス表示
        dl_col1, dl_col2 = st.columns([2.2, 1])
        with dl_col1:
            save_info = []
            if btr.get("run_id"):
                st_badge = {"completed": "完了", "running": "途中保存", "partial": "一部完了"}.get(btr.get("status", "completed"), btr.get("status", ""))
                save_info.append(f"DB履歴 #{btr['run_id']} ({st_badge})")
            if btr.get("export_json_path"):
                save_info.append(f"JSON: `{os.path.basename(btr['export_json_path'])}`")
            if save_info:
                st.caption("💾 自動保存済み: " + " ／ ".join(save_info))
        with dl_col2:
            zip_bytes = _build_backtest_zip_bytes(btr, label_map=label_map)
            zip_name = f"backtest_all_{datetime.now().strftime('%Y%m%d_%H%M')}.zip"
            st.download_button(
                "📥 全結果をまとめてダウンロード（ZIP）",
                data=zip_bytes,
                file_name=zip_name,
                mime="application/zip",
                use_container_width=True,
                help="summary.csv（横断比較）・details.csv（詳細指標）・trades.csv（全約定・判断ログ＋参考ニュース）をまとめてダウンロードします。",
            )

        if len(tks) > 1:
            st.success(f"✅ 複数銘柄バックテスト完了！ (全 {len(tks)} 銘柄 / {btr['strategy_label']} / {btr.get('period_days', 120)}日間) — 画面を操作しても結果は保持されます")

            # ── 複数銘柄 横断比較サマリー ──
            st.subheader("🏆 全銘柄 横断パフォーマンス・ランキング比較")
            st.caption("全選択銘柄における各エンジンの収益率と勝率を一覧比較します。")

            summary_rows = []
            py_rets, ol_rets, cl_rets, bh_rets = [], [], [], []

            for tk in tks:
                tk_data = res_by_tk.get(tk)
                if not tk_data: continue
                df_res_t = tk_data["df_res"]
                stats_t = tk_data["stats"]

                bh_f = float(df_res_t.iloc[-1]["BH_Equity"])
                bh_r = ((bh_f - saved_cap) / saved_cap) * 100.0
                bh_rets.append(bh_r)

                py_r = stats_t.get("Python", {}).get("return", 0.0)
                py_rets.append(py_r)

                ol_key = "Ollama" if "Ollama" in stats_t else "Ollama代理"
                ol_r = stats_t.get(ol_key, {}).get("return", 0.0)
                ol_rets.append(ol_r)

                cl_key = "Cloud" if "Cloud" in stats_t else "クラウドAI代理"
                cl_r = stats_t.get(cl_key, {}).get("return", 0.0)
                cl_rets.append(cl_r)

                candidates = [("⚙️Python", py_r), ("🖥️Ollama", ol_r), ("☁️Cloud", cl_r), ("📌B&H", bh_r)]
                best_eng, best_val = max(candidates, key=lambda x: x[1])

                summary_rows.append({
                    "銘柄": tk,
                    "Buy&Hold収益率": f"{bh_r:+.2f}%",
                    "Python収益率": f"{py_r:+.2f}%",
                    "Ollama収益率": f"{ol_r:+.2f}%",
                    "Cloud収益率": f"{cl_r:+.2f}%",
                    "最高成績": f"{best_eng} ({best_val:+.1f}%)",
                    "Python勝率": f"{stats_t.get('Python', {}).get('winrate', 0.0):.1f}%",
                    "Ollama勝率": f"{stats_t.get(ol_key, {}).get('winrate', 0.0):.1f}%",
                    "Cloud勝率": f"{stats_t.get(cl_key, {}).get('winrate', 0.0):.1f}%"
                })

            m1, m2, m3, m4 = st.columns(4)
            if py_rets:
                m1.metric("⚙️ Python 平均収益率", f"{sum(py_rets)/len(py_rets):+.2f}%")
                m2.metric("🖥️ Ollama 平均収益率", f"{sum(ol_rets)/len(ol_rets):+.2f}%")
                m3.metric("☁️ Cloud 平均収益率", f"{sum(cl_rets)/len(cl_rets):+.2f}%")
                m4.metric("📌 Buy&Hold 平均", f"{sum(bh_rets)/len(bh_rets):+.2f}%")

            st.dataframe(pd.DataFrame(summary_rows).set_index("銘柄"), use_container_width=True)
            st.divider()

            # ── 銘柄別 詳細ダッシュボード（タブ切り替え） ──
            st.subheader("🔍 銘柄別 詳細ダッシュボード & 損失分析")
            tk_tabs = st.tabs([f"📌 {tk}" for tk in tks])
            for tk, t_tab in zip(tks, tk_tabs):
                with t_tab:
                    tk_data = res_by_tk.get(tk)
                    if tk_data:
                        render_single_ticker_backtest(
                            tk_data["df_res"], tk_data["stats"], tk, saved_cap, label_map, color_map
                        )
        else:
            single_tk = tks[0]
            tk_data = res_by_tk.get(single_tk, {"df_res": btr.get("df_res"), "stats": btr.get("stats")})
            n_d = tk_data.get("n_days", btr.get("n_days", btr.get("period_days", 120)))
            st.success(f"✅ バックテスト完了！ ({single_tk} / {btr['strategy_label']} / {n_d}営業日) — 画面を操作しても結果は保持されます")
            render_single_ticker_backtest(
                tk_data["df_res"], tk_data["stats"], single_tk, saved_cap, label_map, color_map
            )

# ------------------------------------------------------------------------------
# タブ5: ニュース & ベクトルDB
# ------------------------------------------------------------------------------
with tab_news:
    st.subheader("🗄️ ニュース & ベクトル検索DB")
    stats_info = get_news_stats()

    # 統計情報（4カード）
    ns1, ns2, ns3, ns4 = st.columns(4)
    ns1.metric("DB総件数", f"{stats_info['total']:,} 件")
    ns2.metric("重複候補", f"{stats_info['dup_candidates']} 件", delta="削除推奨" if stats_info['dup_candidates'] > 0 else "クリーン")
    ns3.metric("収録銘柄数", f"{len(stats_info['by_ticker'])} 種類以上")
    ns4.metric("検索方式", "TF-IDF", delta="SQLite → メモリ検索")

    st.caption("💡 SQLite (`stock_research.db`) に保存されたニュース本文をメモリに読み込み、検索時に単語＋2文字N-gramの TF-IDF コサイン類似度で関連ニュースを抽出しています。")

    if stats_info["dup_candidates"] > 0:
        st.markdown(f'<div class="dup-warn">⚠️ <strong>重複候補が {stats_info["dup_candidates"]} 件検出されました。</strong>重複ニュースはLLMの判断に偏りを生む可能性があります。「重複削除」で整理できます。</div>', unsafe_allow_html=True)

    # ── ベクトル検索テスト（RAGプレビュー） ──────────────────────────────────
    with st.expander("🔍 ベクトル検索テスト（どのニュースがLLMに渡されるか確認）", expanded=True):
        vq1, vq2, vq3 = st.columns([2, 1.4, 0.8])
        with vq1:
            vec_query = st.text_input("検索キーワード または 銘柄コード", value=ticker_input, placeholder="例: 7203.T / 半導体 / 円安", key="vec_preview_query")
        with vq2:
            vec_mode = st.selectbox("検索モード", ["🌐 全体検索 (キーワード)", "🖥️ Ollama用 (企業IR特化)", "☁️ クラウド用 (大局マクロ特化)"], key="vec_preview_mode")
        with vq3:
            vec_topk = st.slider("表示件数", 2, 10, 4, key="vec_preview_topk")

        if vec_query.strip():
            if vec_mode.startswith("🖥️"):
                _, preview_docs = get_rag_context_ollama(vec_query.strip(), all_docs, top_k=vec_topk)
            elif vec_mode.startswith("☁️"):
                _, preview_docs = get_rag_context_cloud(vec_query.strip(), all_docs, top_k=vec_topk)
            else:
                preview_docs = compute_vector_similarity(vec_query.strip(), all_docs, top_k=vec_topk)
            _render_rag_cards(preview_docs, empty_msg="一致するニュースがありません。")

    st.divider()
    # ── 収集・重複整理 ───────────────────────────────────────────────────────
    st.markdown("#### 🛠️ ニュース収集 & 重複整理")
    ac1, ac2, ac3 = st.columns(3)
    with ac1:
        st.markdown("**📰 最新ニュース収集**")
        st.caption("Yahoo / NHK / PR TIMES 等から一括取得")
        if st.button("🚀 全銘柄ニュース収集", type="primary", use_container_width=True):
            with st.spinner("スクレイピング中..."):
                cnt = scrape_market_news(watchlist)
                all_docs = get_all_docs_cached()
            st.rerun()
        if st.session_state.get("last_scrape_summary"):
            ss = st.session_state["last_scrape_summary"]
            src_summary = " / ".join(f"{k}: {v}" for k, v in ss.get("sources", {}).items())
            st.caption(f"直近収集: 新規 {ss.get('saved', 0)} 件（{src_summary}）")
    with ac2:
        st.markdown("**⚡ 高速重複削除**")
        st.caption("タイトル先頭40文字が同じ重複を一括削除")
        if st.button("高速削除を実行", use_container_width=True):
            with st.spinner("重複削除中（高速モード）..."):
                before, deleted = deduplicate_news_fast()
                get_all_docs_cached()
            st.success(f"✅ {before}件 → {before-deleted}件（{deleted}件削除）")
            st.rerun()
    with ac3:
        st.markdown("**🔍 精密重複削除（Jaccard類似度）**")
        sim_thresh = st.slider("類似度閾値", 0.5, 0.9, 0.65, 0.05, help="0.65 = 単語の65%が重なっていたら重複とみなす")
        if st.button("精密削除を実行", use_container_width=True):
            with st.spinner("類似度計算中..."):
                before, deleted = deduplicate_news_precise(threshold=sim_thresh)
                get_all_docs_cached()
            st.success(f"✅ {before}件 → {before-deleted}件（{deleted}件削除、閾値{sim_thresh}）")
            st.rerun()

    with st.expander("➕ 手動でニュースを1件追加", expanded=False):
        with st.form("add_news"):
            f1, f2 = st.columns([1, 2])
            m_tk = f1.text_input("銘柄コード", ticker_input or "7203.T")
            m_ttl = f2.text_input("見出し")
            m_body = st.text_area("本文", height=70)
            if st.form_submit_button("DBに登録"):
                if m_ttl:
                    conn2 = get_db()
                    conn2.cursor().execute("INSERT OR IGNORE INTO news (ticker,title,content,source) VALUES (?,?,?,'MANUAL');", (m_tk.upper(), m_ttl, m_body))
                    conn2.commit()
                    conn2.close()
                    if "all_news_docs" in st.session_state:
                        del st.session_state["all_news_docs"]
                    st.success("登録完了！")
                    st.rerun()

    st.divider()
    st.markdown(f"#### 📚 DB登録ニュース一覧（全{n_docs}件）")
    conn3 = get_db()
    df_news = pd.read_sql_query("SELECT id,ticker,title,source,created_at FROM news ORDER BY id DESC;", conn3)
    conn3.close()
    if not df_news.empty:
        fl1, fl2 = st.columns([1, 2])
        tk_opts = ["すべて"] + sorted(df_news["ticker"].dropna().unique().tolist())
        sel_tk_filter = fl1.selectbox("銘柄フィルタ", tk_opts, index=0, key="news_tk_filter")
        kw_filter = fl2.text_input("タイトル検索", "", placeholder="キーワードで絞り込み...", key="news_kw_filter")
        df_filtered = df_news
        if sel_tk_filter != "すべて":
            df_filtered = df_filtered[df_filtered["ticker"] == sel_tk_filter]
        if kw_filter.strip():
            df_filtered = df_filtered[df_filtered["title"].str.contains(kw_filter.strip(), case=False, na=False)]
        st.caption(f"表示件数: {len(df_filtered):,} / {len(df_news):,} 件")
        st.dataframe(df_filtered, use_container_width=True, height=380)
    else:
        st.caption("ニュースがありません。")

# ==============================================================================
# 15. 自律運用モード
# ==============================================================================
if auto_pilot:
    time.sleep(1)
    prog = st.progress(0); stat_txt = st.empty()
    for s in range(interval):
        stat_txt.text(f"次回自動実行まで: {interval-s}秒 / エンジン: {' / '.join(active_labels)}")
        prog.progress((s+1)/interval); time.sleep(1)
    sp3 = st.empty()
    scrape_market_news(watchlist); all_docs = get_all_docs_cached()
    logs3, _, _, _ = run_all_engines_autopilot(
        watchlist, strategy, all_docs, eng_ollama, ollama_model,
        eng_cloud, cloud_provider, cloud_api_key,
        status_ph=sp3, interval=interval, cloud_model=cloud_model,
        enable_risk_mgmt=enable_risk_mgmt
    )
    sp3.empty()
    for l in logs3: st.toast(l)
    st.rerun()
