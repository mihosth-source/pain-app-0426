# 痛みへの気づきトレーニング 完全版

患者が痛みを言葉にしていない場面でも、観察・解釈・看護行動を結びつけて考えるための Streamlit 教材アプリです。

## 追加した機能

- 完全版CSV
  - `implicit_knowledge.csv`：180行
  - `case_bank.csv`：60行
- ベクトル検索
  - sentence-transformersで文章をベクトル化
  - FAISSで意味的に近い暗黙知・事例を検索
  - ライブラリが読めない場合はキーワード検索にフォールバック
- 学習ログ分析
  - 学習者IDごとに入力、モード、スコア、観点を記録
  - アプリ内でログ確認・CSVダウンロード可能
- 個別最適化
  - 学習者ごとの弱い観点、頻出背景、平均スコアをもとに検索を補正
  - 推奨難易度を自動表示
- 学習者向けUI
  - カード型表示
  - 見落とし注意ラベル
  - 段階的ヒント

## ファイル構成

```text
pain_app_enhanced/
├ app.py
├ implicit_knowledge.csv
├ case_bank.csv
├ requirements.txt
├ README.md
├ .gitignore
└ .streamlit/
   └ config.toml
```

## 起動方法

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloudで公開する場合

このフォルダの中身をGitHubリポジトリにアップロードし、Streamlit Cloudで `app.py` を指定してDeployしてください。

## 注意

OpenAI APIなどの生成AI APIキーは不要です。初回起動時は埋め込みモデルを読み込むため、少し時間がかかります。
