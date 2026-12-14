# 🔬 3エンジン比較 自動取引研究システム

ローカルLLM（Ollama）・クラウドAI（Google Gemini / OpenAI）・純粋テクニカルルール（Python）の3つのエンジンを同一環境・同一データ上で比較検証できる、Streamlit 製の株式取引シミュレーション＆バックテストアプリです。

> ⚠️ **免責事項**: 本システムは探究学習・研究・シミュレーション目的のツールであり、実際の投資助言や利益を保証するものではありません。取引実行はすべてローカルDB上の仮想資金で行われます。

---

## 主な機能

1. **💼 ポートフォリオ比較**: 各エンジン（初期資本100万円）の仮想ポートフォリオ資産推移・勝率・プロフィットファクター（PF）・最大ドローダウン（MDD）・約定履歴を比較表示
2. **🔍 スキャン & 個別分析**: 監視銘柄の一括テクニカルスキャン、個別銘柄のチャート＋XAI（4ステップ思考プロセス）による3者リアルタイム比較
3. **🔎 AIの仕組み**: Pythonの固定計算ルールと、Ollama（企業IR特化）／クラウドAI（大局マクロ特化）のプロンプト比較
4. **📊 バックテスト**:
   - 高速ルール近似 / 実機AI直接推論の切り替え
   - SQLite（`backtest_runs` / `backtest_trades`）への途中経過・完了結果の自動保存と履歴復元
   - 判断時に参照したニュース（RAG）の記録・確認
   - `backtest_results/` への JSON 自動出力と、CSV 3種（`summary.csv` / `details.csv` / `trades.csv`）の ZIP 一括ダウンロード
5. **🗄️ ニュース & ベクトルDB**: Yahoo!ニュース / NHK経済 / PR TIMES / Google News / yfinance からのニュース収集、重複削除（高速 / Jaccard）、TF-IDF コサイン類似度検索のプレビュー

---

## セットアップ手順

### 1. 必要な環境
- **Python 3.11 以上**
- （ローカルAIを使う場合）**[Ollama](https://ollama.com/)**
- （クラウドAIを使う場合）**Google AI Studio（Gemini API）** または **OpenAI API** の API キー

### 2. リポジトリの取得とライブラリ導入
```bash
git clone <このリポジトリのURL>
cd <リポジトリフォルダ>
pip install -r requirements.txt
```

### 3. 環境変数（`.env`）の設定（クラウドAIを使う場合）
テンプレートをコピーして `.env` を作成し、API キーを設定してください（`.env` は `.gitignore` で除外されているため GitHub に公開されません）。

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

`.env` の中身を編集：
```env
GEMINI_API_KEY=あなたのGoogle_AI_Studio_APIキー
```
※ サイドバーのパスワード欄から直接入力することも可能です。

### 4. ローカルAI（Ollama）の準備（使う場合）
Ollama をインストール・起動した状態で、任意の日本語対応モデル（例：`qwen3:8b` や `gemma4:12b`）をダウンロードします。
```bash
ollama pull qwen3:8b
ollama pull gemma4:12b
```

### 5. アプリの起動
```bash
python -m streamlit run app.py --server.port 8501
```
Windows の場合は `起動.bat` をダブルクリックして起動することもできます（`python` に `streamlit` が入っている環境が必要です）。
起動後、ブラウザで `http://localhost:8501` を開いてください。

---

## 初回利用時のヒント
- 初回起動時に `stock_research.db` が自動作成されます。まず **「🗄️ ニュース & ベクトルDB」** タブの **「🚀 全銘柄ニュース収集」** を押すと、各銘柄のニュースが DB に蓄積されます。
- 週末や市場休場中で株価が動かない場合は、**「📊 バックテスト」** タブから過去の値動きを使ってすぐに3エンジンの比較検証を行えます。
