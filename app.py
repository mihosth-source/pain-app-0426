import io
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    import faiss
    from sentence_transformers import SentenceTransformer
except Exception:
    faiss = None
    SentenceTransformer = None

st.set_page_config(page_title="痛みへの気づきトレーニング", page_icon="🌿", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
IMPLICIT_PATH = BASE_DIR / "implicit_knowledge.csv"
CASE_PATH = BASE_DIR / "case_bank.csv"
LOG_PATH = BASE_DIR / "learning_logs.csv"

IMPLICIT_COLUMNS = [
    "id", "category", "focus", "cue", "interpretation", "action", "example",
    "context", "level", "misleading", "reflection_question", "search_terms",
]
CASE_COLUMNS = [
    "case_id", "step", "case_title", "situation", "patient_info", "observation_points",
    "teaching_point", "missed_point", "learner_prompt", "level",
]

ANSWER_RUBRIC: Dict[str, List[str]] = {
    "表情": ["表情", "顔", "しかめ", "眉間", "こわば"],
    "動作": ["動き", "動作", "姿勢", "体位", "かばう", "歩行", "離床", "寝返り"],
    "バイタル": ["脈", "血圧", "呼吸", "spo2", "バイタル", "発汗", "体温"],
    "生活": ["食事", "食欲", "睡眠", "眠", "生活", "活動", "排泄", "清潔"],
    "関係性": ["遠慮", "我慢", "不安", "訴え", "言いにく", "関係", "安心"],
    "看護行動": ["観察", "確認", "聴く", "聞く", "声", "記録", "報告", "評価", "調整"],
}

EXPANSION_DICT: Dict[str, List[str]] = {
    "認知症": ["行動変化", "拒否", "非言語サイン", "普段との違い"],
    "高齢": ["我慢", "遠慮", "生活行動の変化", "ADL低下"],
    "術後": ["創部痛", "体動時痛", "離床困難", "深呼吸を避ける"],
    "がん": ["慢性疼痛", "倦怠感", "不眠", "全人的苦痛"],
    "表情": ["顔をしかめる", "眉間のしわ", "苦悶表情"],
    "動かない": ["活動量低下", "体動減少", "離床困難"],
    "眠れない": ["不眠", "夜間痛", "睡眠障害"],
    "食べない": ["食欲低下", "摂取量低下", "倦怠感"],
    "痛いと言わない": ["我慢", "遠慮", "非言語サイン"],
}

st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
.hero {background: linear-gradient(135deg, #F0F7F6 0%, #FFFDF3 100%); padding: 1.5rem 1.7rem; border-radius: 24px; border: 1px solid #DDEBE8; margin-bottom: 1rem;}
.hero-title {font-size: 2.05rem; font-weight: 800; color: #263238; margin-bottom: .25rem;}
.hero-sub {font-size: 1rem; color: #516366; line-height: 1.7;}
.soft-card {background: #FFFFFF; padding: 1rem 1.1rem; border-radius: 18px; border: 1px solid #E1ECEA; box-shadow: 0 2px 12px rgba(38,50,56,.05); margin-bottom: .85rem;}
.hint {background: #FFF9E8; border-left: 6px solid #E7B955; padding: .8rem 1rem; border-radius: 14px; color:#51472F; margin: .7rem 0 1rem;}
.badge {display:inline-block; padding:.18rem .55rem; border-radius:999px; background:#EAF4F3; color:#315F60; font-size:.78rem; font-weight:700; margin-right:.35rem;}
.warn-badge {display:inline-block; padding:.18rem .55rem; border-radius:999px; background:#FFF1E8; color:#9A4B1F; font-size:.78rem; font-weight:700; margin-right:.35rem;}
.metric-card {background:#F7FBFA; padding:.8rem 1rem; border-radius:16px; border:1px solid #DDEBE8;}
.small {color:#607174; font-size:.9rem;}
</style>
""", unsafe_allow_html=True)


def normalize_text(text: str) -> str:
    text = str(text).lower().strip().replace("　", " ")
    text = re.sub(r"[。、・,，．.!！?？\n\r\t:：/／（）()\[\]【】]", " ", text)
    return re.sub(r"\s+", " ", text)


def ensure_columns(df: pd.DataFrame, required: List[str]) -> pd.DataFrame:
    for col in required:
        if col not in df.columns:
            df[col] = ""
    return df[required].fillna("").reset_index(drop=True)


@st.cache_data
def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    implicit_df = pd.read_csv(IMPLICIT_PATH, encoding="utf-8-sig")
    case_df = pd.read_csv(CASE_PATH, encoding="utf-8-sig")
    return ensure_columns(implicit_df, IMPLICIT_COLUMNS), ensure_columns(case_df, CASE_COLUMNS)


def make_implicit_text(row: pd.Series) -> str:
    parts = [
        row.get("category", ""), row.get("focus", ""), row.get("cue", ""),
        row.get("interpretation", ""), row.get("action", ""), row.get("example", ""),
        row.get("context", ""), row.get("level", ""), row.get("search_terms", ""),
    ]
    return "。".join([str(p) for p in parts if str(p).strip()])


def make_case_text(row: pd.Series) -> str:
    parts = [
        row.get("case_title", ""), row.get("situation", ""), row.get("patient_info", ""),
        row.get("observation_points", ""), row.get("teaching_point", ""), row.get("missed_point", ""),
        row.get("learner_prompt", ""), row.get("level", ""),
    ]
    return "。".join([str(p) for p in parts if str(p).strip()])


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    if SentenceTransformer is None:
        return None
    return SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


@st.cache_resource(show_spinner=False)
def build_vector_index(texts: Tuple[str, ...]):
    model = load_embedding_model()
    if model is None or faiss is None:
        return None
    embeddings = model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False).astype("float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def expand_query(query: str, profile: Dict | None = None) -> List[str]:
    query_n = normalize_text(query)
    queries = [query]
    for key, words in EXPANSION_DICT.items():
        if key in query_n:
            queries.extend([f"{query} {word}" for word in words])
    if profile:
        weak = profile.get("weak_dimensions", [])[:2]
        fav_context = profile.get("frequent_context", "")
        for dim in weak:
            queries.append(f"{query} {dim} 観察 解釈 看護行動")
        if fav_context:
            queries.append(f"{query} {fav_context} 痛みのサイン")
    if len(queries) == 1:
        queries.append(f"{query} 表情 動作 生活 関係性 病態 看護行動")
    return list(dict.fromkeys(queries))[:10]


def keyword_search(query: str, df: pd.DataFrame, text_func, top_k: int) -> List[dict]:
    q_words = set(normalize_text(query).split())
    hits = []
    for _, row in df.iterrows():
        text = normalize_text(text_func(row))
        score = sum(1 for w in q_words if w and w in text)
        for w in q_words:
            if len(w) >= 2 and w in text:
                score += 0.5
        if score > 0:
            item = row.to_dict()
            item["score"] = round(float(score), 3)
            item["search_method"] = "キーワード検索"
            hits.append(item)
    hits = sorted(hits, key=lambda x: x["score"], reverse=True)
    return hits[:top_k]


def vector_search(query: str, df: pd.DataFrame, text_func, top_k: int, profile: Dict | None = None) -> List[dict]:
    texts = tuple(text_func(row) for _, row in df.iterrows())
    index = build_vector_index(texts)
    model = load_embedding_model()
    if index is None or model is None:
        return keyword_search(query, df, text_func, top_k)
    all_hits = []
    for expanded in expand_query(query, profile):
        q_vec = model.encode([expanded], convert_to_numpy=True, show_progress_bar=False).astype("float32")
        faiss.normalize_L2(q_vec)
        scores, indices = index.search(q_vec, min(top_k, len(df)))
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = df.iloc[int(idx)].to_dict()
            boost = 0.0
            if profile:
                if item.get("category") in profile.get("weak_dimensions", []):
                    boost += 0.05
                if item.get("context") == profile.get("frequent_context", ""):
                    boost += 0.03
            item["score"] = round(float(score) + boost, 3)
            item["expanded_query"] = expanded
            item["search_method"] = "ベクトル検索"
            all_hits.append(item)
    unique = []
    seen = set()
    for item in sorted(all_hits, key=lambda x: x["score"], reverse=True):
        key = item.get("id") or f"{item.get('case_id')}-{item.get('step')}"
        if key not in seen:
            unique.append(item)
            seen.add(key)
    return unique[:top_k]


def evaluate_answer(answer: str) -> Tuple[int, Dict[str, bool]]:
    answer_n = normalize_text(answer)
    detail = {k: any(w in answer_n for w in words) for k, words in ANSWER_RUBRIC.items()}
    return sum(detail.values()), detail


def feedback_text(answer: str) -> Tuple[int, Dict[str, bool], str]:
    score, detail = evaluate_answer(answer)
    good = [k for k, v in detail.items() if v]
    missing = [k for k, v in detail.items() if not v]
    lines = [f"総合スコア：{score} / 6"]
    if good:
        lines.append("よい視点：" + "、".join(good))
    if missing:
        lines.append("次に広げたい視点：" + "、".join(missing[:3]))
    if "看護行動" in missing:
        lines.append("観察した後に、何を確認し、どう関わるかまで書くと実践的になります。")
    return score, detail, "\n".join(lines)


def init_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "learner_profiles" not in st.session_state:
        st.session_state.learner_profiles = {}


def get_profile(learner_id: str) -> Dict:
    profiles = st.session_state.learner_profiles
    if learner_id not in profiles:
        profiles[learner_id] = {
            "count": 0, "avg_score": None, "scores": [], "weak_dimensions": [],
            "used_categories": {}, "used_contexts": {}, "frequent_context": "", "recommended_level": "初級",
        }
    return profiles[learner_id]


def update_profile(learner_id: str, score: int | None, detail: Dict[str, bool] | None, categories: List[str], contexts: List[str]):
    profile = get_profile(learner_id)
    profile["count"] += 1
    if score is not None:
        profile["scores"].append(score)
        profile["avg_score"] = round(sum(profile["scores"]) / len(profile["scores"]), 2)
        if profile["avg_score"] >= 5:
            profile["recommended_level"] = "上級"
        elif profile["avg_score"] >= 3.5:
            profile["recommended_level"] = "中級"
        else:
            profile["recommended_level"] = "初級"
    if detail:
        profile["weak_dimensions"] = [k for k, v in detail.items() if not v]
    for cat in categories:
        profile["used_categories"][cat] = profile["used_categories"].get(cat, 0) + 1
    for ctx in contexts:
        profile["used_contexts"][ctx] = profile["used_contexts"].get(ctx, 0) + 1
    if profile["used_contexts"]:
        profile["frequent_context"] = max(profile["used_contexts"], key=profile["used_contexts"].get)


def append_log(learner_id: str, mode: str, query: str, score: int | None, detail: Dict[str, bool] | None):
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "learner_id": learner_id,
        "mode": mode,
        "query": query[:500],
        "score": "" if score is None else score,
        "covered_dimensions": "、".join([k for k, v in (detail or {}).items() if v]),
        "missing_dimensions": "、".join([k for k, v in (detail or {}).items() if not v]),
    }
    st.session_state.history.append(row)
    pd.DataFrame([row]).to_csv(LOG_PATH, mode="a", header=not LOG_PATH.exists(), index=False, encoding="utf-8-sig")


def download_csv_button(label: str, df: pd.DataFrame, filename: str):
    st.download_button(label, df.to_csv(index=False, encoding="utf-8-sig"), file_name=filename, mime="text/csv", use_container_width=True)


def render_result_cards(items: List[dict]):
    for item in items:
        misleading = str(item.get("misleading", "0")) == "1"
        badge = "<span class='warn-badge'>見落とし注意</span>" if misleading else ""
        st.markdown(f"""
        <div class="soft-card">
          <span class="badge">{item.get('category','')}</span><span class="badge">{item.get('context','')}</span><span class="badge">{item.get('level','')}</span>{badge}
          <h4 style="margin:.55rem 0 .35rem 0;">{item.get('focus','')}</h4>
          <p><b>👀 観察の手がかり：</b>{item.get('cue','')}</p>
          <p><b>💡 解釈：</b>{item.get('interpretation','')}</p>
          <p><b>🩺 次の看護行動：</b>{item.get('action','')}</p>
          <p class="small">検索方法：{item.get('search_method','')}／類似度：{item.get('score','')}</p>
        </div>
        """, unsafe_allow_html=True)


def main():
    init_state()
    implicit_df, case_df = load_data()
    st.markdown("""
    <div class="hero">
      <div class="hero-title">🌿 痛みへの気づきトレーニング</div>
      <div class="hero-sub">患者さんの様子から、痛みのサインを多面的に考えるための学習アプリです。ベクトル検索、学習ログ、個別最適化に対応しています。</div>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.header("学習設定")
        learner_id = st.text_input("学習者ID", value="student_001")
        profile = get_profile(learner_id)
        st.caption(f"おすすめ難易度：{profile['recommended_level']}")
        mode = st.radio("モード", ["自由質問", "ケース学習", "振り返り", "学習ログ分析", "教材データ"])
        selected_level = st.selectbox("難易度", ["自動", "初級", "中級", "上級"])
        selected_context = st.selectbox("患者背景", ["指定なし"] + sorted([c for c in implicit_df["context"].unique() if c]))
        personalized = st.toggle("個別最適化を使う", value=True)
        if st.button("この学習者の履歴をリセット", use_container_width=True):
            st.session_state.learner_profiles[learner_id] = {
                "count": 0, "avg_score": None, "scores": [], "weak_dimensions": [],
                "used_categories": {}, "used_contexts": {}, "frequent_context": "", "recommended_level": "初級",
            }
            st.success("リセットしました")

    working_implicit = implicit_df.copy()
    level_for_filter = profile["recommended_level"] if selected_level == "自動" else selected_level
    if level_for_filter != "自動":
        working_implicit = working_implicit[working_implicit["level"] == level_for_filter]
    if selected_context != "指定なし":
        working_implicit = working_implicit[working_implicit["context"] == selected_context]
    if working_implicit.empty:
        working_implicit = implicit_df.copy()

    active_profile = profile if personalized else None

    if mode == "自由質問":
        st.subheader("自由質問モード")
        st.markdown("<div class='hint'>例：顔をしかめていて、寝返りのたびに動きが止まる。痛いとは言わないが食欲も落ちている。</div>", unsafe_allow_html=True)
        query = st.text_area("患者さんの様子や気づきを入力してください", height=130)
        top_k = st.slider("表示する視点の数", 3, 12, 6)
        if st.button("学習の視点を表示", type="primary", use_container_width=True):
            if not query.strip():
                st.warning("入力してください。")
            else:
                with st.spinner("ベクトル検索で関連する暗黙知を探しています。"):
                    hits = vector_search(query, working_implicit, make_implicit_text, top_k, active_profile)
                    cases = vector_search(query, case_df, make_case_text, 3, active_profile)
                render_result_cards(hits)
                if cases:
                    st.markdown("### 関連ケース")
                    st.dataframe(pd.DataFrame(cases)[CASE_COLUMNS + ["score"]], use_container_width=True, hide_index=True)
                cats = [h.get("category", "") for h in hits]
                ctxs = [h.get("context", "") for h in hits]
                update_profile(learner_id, None, None, cats, ctxs)
                append_log(learner_id, "自由質問", query, None, None)

    elif mode == "ケース学習":
        st.subheader("ケース学習モード")
        titles = case_df["case_title"].drop_duplicates().tolist()
        title = st.selectbox("事例を選択", titles)
        rows = case_df[case_df["case_title"] == title].sort_values("step")
        first = rows.iloc[0]
        st.markdown(f"<div class='soft-card'><h4>{title}</h4><p>{first['situation']}</p><p><b>患者情報：</b>{first['patient_info']}</p></div>", unsafe_allow_html=True)
        st.markdown("#### 段階的ヒント")
        for _, r in rows.iterrows():
            with st.expander(f"Step {r['step']}：{r['learner_prompt']}"):
                st.write(r["observation_points"])
        answer = st.text_area("痛みを疑う根拠・観察したいこと・関わりを書いてください", height=170)
        col1, col2 = st.columns(2)
        if col1.button("フィードバック", use_container_width=True):
            if not answer.strip():
                st.warning("まず自分の考えを書いてください。")
            else:
                score, detail, fb = feedback_text(answer)
                st.info(fb)
                update_profile(learner_id, score, detail, [], [])
                append_log(learner_id, "ケース学習", f"{title}｜{answer}", score, detail)
        if col2.button("関連する暗黙知を検索", use_container_width=True):
            seed = f"{first['situation']} {first['patient_info']} {answer}"
            hits = vector_search(seed, working_implicit, make_implicit_text, 5, active_profile)
            render_result_cards(hits)

    elif mode == "振り返り":
        st.subheader("振り返りモード")
        reflection = st.text_area("今日の学び・迷った点・次に観察したいことを書いてください", height=220)
        if st.button("振り返りを分析", type="primary", use_container_width=True):
            if not reflection.strip():
                st.warning("入力してください。")
            else:
                score, detail, fb = feedback_text(reflection)
                st.info(fb)
                hits = vector_search(reflection, working_implicit, make_implicit_text, 4, active_profile)
                st.markdown("### 次に確認したい視点")
                render_result_cards(hits)
                update_profile(learner_id, score, detail, [h.get("category", "") for h in hits], [h.get("context", "") for h in hits])
                append_log(learner_id, "振り返り", reflection, score, detail)

    elif mode == "学習ログ分析":
        st.subheader("学習ログ分析")
        log_df = pd.DataFrame(st.session_state.history)
        if LOG_PATH.exists():
            file_log = pd.read_csv(LOG_PATH, encoding="utf-8-sig")
            log_df = pd.concat([file_log, log_df], ignore_index=True).drop_duplicates()
        learner_log = log_df[log_df["learner_id"] == learner_id] if not log_df.empty and "learner_id" in log_df.columns else pd.DataFrame()
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"<div class='metric-card'><b>学習回数</b><br><span style='font-size:1.7rem'>{len(learner_log)}</span></div>", unsafe_allow_html=True)
        avg = pd.to_numeric(learner_log.get("score", pd.Series(dtype=float)), errors="coerce").mean() if not learner_log.empty else np.nan
        c2.markdown(f"<div class='metric-card'><b>平均スコア</b><br><span style='font-size:1.7rem'>{'' if np.isnan(avg) else round(avg,2)}</span></div>", unsafe_allow_html=True)
        c3.markdown(f"<div class='metric-card'><b>推奨難易度</b><br><span style='font-size:1.7rem'>{profile['recommended_level']}</span></div>", unsafe_allow_html=True)
        st.markdown("### 個別最適化プロファイル")
        st.json(profile)
        if not learner_log.empty:
            st.dataframe(learner_log, use_container_width=True, hide_index=True)
            download_csv_button("この学習者のログをCSVでダウンロード", learner_log, f"learning_log_{learner_id}.csv")
        else:
            st.caption("まだログがありません。")

    else:
        st.subheader("教材データ")
        st.write(f"暗黙知データ：{len(implicit_df)}行／ケースデータ：{len(case_df)}行")
        tab1, tab2 = st.tabs(["暗黙知CSV", "ケースCSV"])
        with tab1:
            st.dataframe(implicit_df, use_container_width=True, hide_index=True)
            download_csv_button("implicit_knowledge.csv をダウンロード", implicit_df, "implicit_knowledge.csv")
        with tab2:
            st.dataframe(case_df, use_container_width=True, hide_index=True)
            download_csv_button("case_bank.csv をダウンロード", case_df, "case_bank.csv")

if __name__ == "__main__":
    main()
