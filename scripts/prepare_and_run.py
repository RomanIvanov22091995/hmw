#!/usr/bin/env python3
"""Подготовка корпуса и прогон topic-drift экспериментов. Результаты -> results/."""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymorphy3
import seaborn as sns
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

SEED = 42
np.random.seed(SEED)
RANDOM_STATE = SEED

# Telegram / news boilerplate that pollutes topics
EXTRA_STOP = {
    # function words / pronouns / particles
    "это","также","который","которая","которые","которое","этот","эта","эти","этих","этом","этого","этой",
    "быть","мочь","весь","все","всё","свой","наш","ваш","их","его","её","ее","они","она","оно",
    "он","мы","вы","я","ты","или","если","чтобы","когда","уже","ещё","еще","тогда","потом","теперь",
    "только","можно","нужно","нет","да","ли","же","бы","вот","там","тут","здесь","куда","откуда",
    "около","более","менее","очень","просто","сейчас","например","однако","почему","зачем","потому",
    "какой","какая","какие","какое","где","кто","что","чем","чего","как","так","такой","такая","такие",
    "для","при","над","под","без","про","между","через","после","перед","среди","против",
    "один","одна","одно","два","две","три","четыре","пять","шесть","семь","восемь","девять","десять",
    "свой","сама","сам","сами","другой","другая","другие","каждый","любой","самый","всего","много","мало",
    "есть","был","была","были","будет","будут","стать","стал","стала","стать","иметь","стать",
    "год","день","время","раз","сегодня","вчера","завтра","утро","вечер","неделя","месяц",
    # telegram / media boilerplate
    "подписывайтесь","подписаться","подписываться","подписка","канал","ссылка","читать","далее",
    "новость","новости","сми","сообщает","сообщил","сообщила","заявил","заявила","рассказал","рассказала",
    "пишут","пишет","источник","согласно","ранее","пока","пожалуйста","подробнее","материал","редакция",
    "http","https","www","com","ru","html","amp","utm","telegram","телеграм","тг","видео","фото",
    "shot","mash","baza","readovka","москвача",
}

TOKEN_RE = re.compile(r"[а-яёa-z]+", re.IGNORECASE)


def assign_period(ts: pd.Timestamp) -> str | None:
    if pd.isna(ts):
        return None
    y, m = ts.year, ts.month
    if y == 2020:
        return "2020"
    if y == 2021:
        return "2021"
    if y == 2022:
        return "2022-H1" if m <= 6 else "2022-H2"
    if y in (2023, 2024):
        q = (m - 1) // 3 + 1
        return f"{y}-Q{q}"
    return None


PERIOD_ORDER = [
    "2020", "2021", "2022-H1", "2022-H2",
    "2023-Q1", "2023-Q2", "2023-Q3", "2023-Q4",
    "2024-Q1", "2024-Q2", "2024-Q3", "2024-Q4",
]


def load_raw() -> pd.DataFrame:
    path = DATA / "russian_news_telegram_lean.parquet"
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["create_time"], unit="s", errors="coerce")
    df["subsource"] = df["subsource"].astype(str)
    df["language"] = df["language"].astype(str).str.lower()
    df["spam"] = df["spam"].astype(str).str.upper().str.replace(" ", "_")
    df["text"] = df["text"].fillna("").astype(str)
    df["period"] = df["date"].map(assign_period)
    return df


def filter_corpus(df: pd.DataFrame) -> pd.DataFrame:
    m = (
        (df["language"] == "rus")
        & (df["spam"].isin(["NOT_SPAM", "NOTSPAM"]))
        & (df["text"].str.len() >= 40)
        & df["period"].notna()
    )
    out = df.loc[m].copy()
    # отсекаем явный англоязычный мусор / фандом-шум по доле латиницы
    def latin_share(s: str) -> float:
        letters = re.findall(r"[a-zа-яё]", s.lower())
        if not letters:
            return 0.0
        lat = sum(1 for ch in letters if "a" <= ch <= "z")
        return lat / len(letters)

    out["latin_share"] = out["text"].map(latin_share)
    out = out[out["latin_share"] < 0.35].drop(columns=["latin_share"])
    return out.reset_index(drop=True)


def build_stopwords() -> set[str]:
    stops = set(EXTRA_STOP)
    try:
        import nltk
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords

        stops |= set(stopwords.words("russian"))
    except Exception:
        pass
    return stops


def lemmatize_corpus(texts: list[str], cache_path: Path) -> list[list[str]]:
    if cache_path.exists():
        print("load lemmas cache", cache_path)
        with cache_path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    morph = pymorphy3.MorphAnalyzer()
    stops = build_stopwords()
    lemma_cache: dict[str, str] = {}
    docs: list[list[str]] = []
    t0 = time.time()
    for i, text in enumerate(texts):
        tokens = []
        for w in TOKEN_RE.findall(text.lower()):
            if len(w) < 3 or w in stops or w.isdigit():
                continue
            if w not in lemma_cache:
                lemma_cache[w] = morph.parse(w)[0].normal_form
            lem = lemma_cache[w]
            if lem in stops or len(lem) < 3:
                continue
            tokens.append(lem)
        docs.append(tokens)
        if (i + 1) % 10000 == 0:
            print(f"  lemmatized {i+1}/{len(texts)} ({time.time()-t0:.1f}s)")
    with cache_path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"lemmatized {len(docs)} docs in {time.time()-t0:.1f}s")
    return docs


def join_docs(token_docs: list[list[str]]) -> list[str]:
    return [" ".join(d) for d in token_docs]


def top_words_from_matrix(components, feature_names, n=12):
    topics = []
    for row in components:
        idx = np.argsort(row)[::-1][:n]
        topics.append([feature_names[i] for i in idx])
    return topics


def coherence_cv(topics, token_docs, dictionary=None):
    if dictionary is None:
        dictionary = Dictionary(token_docs)
    # фильтр слишком редких/частых — уже на этапе векторизации, здесь мягко
    cm = CoherenceModel(
        topics=topics,
        texts=token_docs,
        dictionary=dictionary,
        coherence="c_v",
        processes=1,
    )
    return float(cm.get_coherence())


def keyword_baseline_topics():
    """Простой rule-based baseline: фиксированные тематические словари."""
    return {
        "конфликт_политика": [
            "война", "украина", "вс", "нато", "фронт", "обстрел", "ракета", "санкция",
            "зеленский", "путин", "мид", "днр", "лнр",
        ],
        "экономика": [
            "рубль", "инфляция", "цена", "нефть", "газ", "бюджет", "банк", "курс",
            "импорт", "экспорт", "санкция", "рынок",
        ],
        "происшествия": [
            "пожар", "дтп", "авария", "убить", "задержать", "полиция", "следствие",
            "взрыв", "пострадавший",
        ],
        "общество": [
            "суд", "закон", "выборы", "протест", "штраф", "мвд", "госдума", "регион",
        ],
        "культура_спорт": [
            "матч", "команда", "фильм", "концерт", "спорт", "чемпионат", "клуб",
        ],
    }


def assign_keyword_topic(tokens: list[str], topic_lex: dict[str, list[str]]) -> str:
    counts = {}
    tokset = set(tokens)
    for name, words in topic_lex.items():
        counts[name] = sum(1 for w in words if w in tokset)
    best = max(counts, key=counts.get)
    if counts[best] == 0:
        return "other"
    return best


def fit_nmf(texts, token_docs, n_topics=10, max_features=5000):
    t0 = time.time()
    vec = TfidfVectorizer(max_features=max_features, min_df=5, max_df=0.6, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    model = NMF(n_components=n_topics, random_state=RANDOM_STATE, max_iter=400, init="nndsvda")
    W = model.fit_transform(X)
    topics = top_words_from_matrix(model.components_, vec.get_feature_names_out(), n=12)
    dictionary = Dictionary(token_docs)
    coh = coherence_cv(topics, token_docs, dictionary)
    elapsed = time.time() - t0
    return {
        "method": "NMF+TF-IDF",
        "n_topics": n_topics,
        "coherence_cv": coh,
        "time_sec": elapsed,
        "topics": topics,
        "model": model,
        "vectorizer": vec,
        "W": W,
    }


def fit_lda_sklearn(texts, token_docs, n_topics=10, max_features=5000):
    t0 = time.time()
    vec = CountVectorizer(max_features=max_features, min_df=5, max_df=0.6)
    X = vec.fit_transform(texts)
    model = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=RANDOM_STATE,
        learning_method="batch",
        max_iter=20,
        n_jobs=1,
    )
    W = model.fit_transform(X)
    topics = top_words_from_matrix(model.components_, vec.get_feature_names_out(), n=12)
    dictionary = Dictionary(token_docs)
    coh = coherence_cv(topics, token_docs, dictionary)
    elapsed = time.time() - t0
    return {
        "method": "LDA(sklearn)+BoW",
        "n_topics": n_topics,
        "coherence_cv": coh,
        "time_sec": elapsed,
        "topics": topics,
        "model": model,
        "vectorizer": vec,
        "W": W,
    }


def fit_lda_gensim(token_docs, n_topics=10):
    t0 = time.time()
    dictionary = Dictionary(token_docs)
    dictionary.filter_extremes(no_below=5, no_above=0.6, keep_n=5000)
    corpus = [dictionary.doc2bow(t) for t in token_docs]
    model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=n_topics,
        random_state=RANDOM_STATE,
        passes=8,
        alpha="auto",
        eta="auto",
        chunksize=1000,
    )
    topics = []
    for tid in range(n_topics):
        words = [w for w, _ in model.show_topic(tid, topn=12)]
        topics.append(words)
    coh = coherence_cv(topics, token_docs, dictionary)
    elapsed = time.time() - t0
    return {
        "method": "LDA(gensim)+BoW",
        "n_topics": n_topics,
        "coherence_cv": coh,
        "time_sec": elapsed,
        "topics": topics,
        "model": model,
        "dictionary": dictionary,
        "corpus": corpus,
    }


def fit_kmeans(texts, token_docs, n_topics=10, max_features=5000):
    t0 = time.time()
    vec = TfidfVectorizer(max_features=max_features, min_df=5, max_df=0.6)
    X = vec.fit_transform(texts)
    km = KMeans(n_clusters=n_topics, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X)
    feature_names = vec.get_feature_names_out()
    topics = []
    for k in range(n_topics):
        center = km.cluster_centers_[k]
        idx = np.argsort(center)[::-1][:12]
        topics.append([feature_names[i] for i in idx])
    dictionary = Dictionary(token_docs)
    coh = coherence_cv(topics, token_docs, dictionary)
    elapsed = time.time() - t0
    return {
        "method": "TF-IDF+KMeans",
        "n_topics": n_topics,
        "coherence_cv": coh,
        "time_sec": elapsed,
        "topics": topics,
        "labels": labels,
        "model": km,
        "vectorizer": vec,
    }


def subsample_idx(n, max_n=3500, seed=SEED):
    if n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False))


def eda_plots(df: pd.DataFrame):
    sns.set_theme(style="whitegrid", context="notebook")

    fig, ax = plt.subplots(figsize=(9, 4))
    counts = df["period"].value_counts().reindex(PERIOD_ORDER).fillna(0)
    counts.plot(kind="bar", ax=ax, color="#2c5f7c")
    ax.set_title("Число постов по периодам (после фильтрации)")
    ax.set_ylabel("документов")
    ax.set_xlabel("")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(FIG / "eda_periods.png", dpi=140)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    top = df["subsource"].value_counts().head(10)
    top.iloc[::-1].plot(kind="barh", ax=ax, color="#6b8f71")
    ax.set_title("Топ-10 каналов по числу постов")
    ax.set_xlabel("документов")
    plt.tight_layout()
    fig.savefig(FIG / "eda_channels.png", dpi=140)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    lens = df["text"].str.len()
    ax.hist(lens.clip(upper=lens.quantile(0.99)), bins=40, color="#c47b5b")
    ax.set_title("Распределение длины текста (символы)")
    ax.set_xlabel("длина")
    ax.set_ylabel("частота")
    plt.tight_layout()
    fig.savefig(FIG / "eda_lengths.png", dpi=140)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    df["emo"].value_counts().plot(kind="bar", ax=ax, color=["#7a7a7a", "#5a8f5a", "#a05a5a"])
    ax.set_title("Распределение эмоций (разметка датасета)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(FIG / "eda_emo.png", dpi=140)
    plt.close()


def main():
    print("=== load ===")
    raw = load_raw()
    df = filter_corpus(raw)
    print("raw", len(raw), "filtered", len(df))
    print(df["period"].value_counts().reindex(PERIOD_ORDER))

    # EDA summary
    eda = {
        "n_raw": int(len(raw)),
        "n_filtered": int(len(df)),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "n_channels": int(df["subsource"].nunique()),
        "period_counts": {k: int(v) for k, v in df["period"].value_counts().items()},
        "channel_counts": {k: int(v) for k, v in df["subsource"].value_counts().head(15).items()},
        "emo_counts": {k: int(v) for k, v in df["emo"].value_counts().items()},
        "mean_len": float(df["text"].str.len().mean()),
        "median_len": float(df["text"].str.len().median()),
    }
    eda_plots(df)
    with (RES / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(eda, f, ensure_ascii=False, indent=2)

    print("=== lemmatize ===")
    texts_all = df["text"].tolist()
    token_docs = lemmatize_corpus(texts_all, DATA / "lemmas_cache.jsonl")
    assert len(token_docs) == len(df)
    df = df.copy()
    df["tokens"] = token_docs
    df["joined"] = join_docs(token_docs)

    # ---------- global method comparison on stratified subsample ----------
    print("=== global method comparison ===")
    idx = subsample_idx(len(df), max_n=6000, seed=SEED)
    sub = df.iloc[idx]
    tok = [token_docs[i] for i in idx]
    joined = sub["joined"].tolist()

    comparison = []
    for n_topics in (8, 10, 12):
        for fitter, name in (
            (fit_nmf, "nmf"),
            (fit_kmeans, "kmeans"),
            (fit_lda_sklearn, "lda_sk"),
        ):
            print(f"  {name} k={n_topics}")
            out = fitter(joined, tok, n_topics=n_topics)
            comparison.append({
                "scope": "global_sample_6k",
                "method": out["method"],
                "n_topics": n_topics,
                "coherence_cv": out["coherence_cv"],
                "time_sec": out["time_sec"],
                "topics": out["topics"],
            })
            print(f"    C_v={out['coherence_cv']:.3f} time={out['time_sec']:.1f}s")

    # gensim LDA once (slower)
    print("  lda_gensim k=10")
    g = fit_lda_gensim(tok, n_topics=10)
    comparison.append({
        "scope": "global_sample_6k",
        "method": g["method"],
        "n_topics": 10,
        "coherence_cv": g["coherence_cv"],
        "time_sec": g["time_sec"],
        "topics": g["topics"],
    })
    print(f"    C_v={g['coherence_cv']:.3f} time={g['time_sec']:.1f}s")

    # keyword baseline "coherence" via treating keyword sets as topics
    lex = keyword_baseline_topics()
    base_topics = list(lex.values())
    # pad topics to similar length already
    dictionary = Dictionary(tok)
    base_coh = coherence_cv(base_topics, tok, dictionary)
    t0 = time.time()
    labels = [assign_keyword_topic(t, lex) for t in tok]
    base_time = time.time() - t0
    comparison.append({
        "scope": "global_sample_6k",
        "method": "Keyword rules (baseline)",
        "n_topics": len(lex),
        "coherence_cv": base_coh,
        "time_sec": base_time,
        "topics": base_topics,
        "label_dist": dict(Counter(labels)),
    })
    print(f"  keyword baseline C_v={base_coh:.3f}")

    # majority baseline: one artificial topic = most frequent words overall
    all_tokens = [w for doc in tok for w in doc]
    top_global = [w for w, _ in Counter(all_tokens).most_common(12)]
    maj_topics = [top_global] * 5  # degenerate
    maj_coh = coherence_cv(maj_topics, tok, dictionary)
    comparison.append({
        "scope": "global_sample_6k",
        "method": "Majority bag-of-words (baseline)",
        "n_topics": 5,
        "coherence_cv": maj_coh,
        "time_sec": 0.0,
        "topics": maj_topics,
    })
    print(f"  majority C_v={maj_coh:.3f}")

    # ---------- period dynamics (NMF primary) ----------
    print("=== period dynamics ===")
    period_rows = []
    period_topics = {}
    for period in PERIOD_ORDER:
        part = df[df["period"] == period]
        if len(part) < 80:
            print(f"  skip {period}: n={len(part)}")
            continue
        idx_p = subsample_idx(len(part), max_n=3500, seed=SEED)
        part = part.iloc[idx_p]
        tok_p = part["tokens"].tolist()
        joined_p = part["joined"].tolist()
        n_topics = 8 if len(part) < 500 else 10
        print(f"  {period} n={len(part)} k={n_topics}")
        nmf = fit_nmf(joined_p, tok_p, n_topics=n_topics)
        lda = fit_lda_sklearn(joined_p, tok_p, n_topics=n_topics)
        km = fit_kmeans(joined_p, tok_p, n_topics=n_topics)
        for out in (nmf, lda, km):
            period_rows.append({
                "period": period,
                "n_docs": int(len(part)),
                "method": out["method"],
                "n_topics": n_topics,
                "coherence_cv": out["coherence_cv"],
                "time_sec": out["time_sec"],
            })
        period_topics[period] = {
            "NMF": nmf["topics"],
            "LDA": lda["topics"],
            "KMeans": km["topics"],
            "coherence": {
                "NMF": nmf["coherence_cv"],
                "LDA": lda["coherence_cv"],
                "KMeans": km["coherence_cv"],
            },
        }
        print(f"    NMF={nmf['coherence_cv']:.3f} LDA={lda['coherence_cv']:.3f} KM={km['coherence_cv']:.3f}")

    # plot period coherence
    pdf = pd.DataFrame(period_rows)
    if len(pdf):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for method, color in [
            ("NMF+TF-IDF", "#2c5f7c"),
            ("LDA(sklearn)+BoW", "#c47b5b"),
            ("TF-IDF+KMeans", "#6b8f71"),
        ]:
            subp = pdf[pdf["method"] == method].set_index("period").reindex(
                [p for p in PERIOD_ORDER if p in set(pdf["period"])]
            )
            ax.plot(subp.index, subp["coherence_cv"], marker="o", label=method, color=color)
        ax.set_ylim(0, 1)
        ax.set_title("Coherence C_v по периодам")
        ax.set_ylabel("C_v")
        ax.legend()
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        fig.savefig(FIG / "coherence_by_period.png", dpi=140)
        plt.close()

    # ---------- channel comparison ----------
    print("=== channels ===")
    top8 = df["subsource"].value_counts().head(8).index.tolist()
    channel_rows = []
    channel_topics = {}
    for ch in top8:
        part = df[df["subsource"] == ch]
        idx_c = subsample_idx(len(part), max_n=3000, seed=SEED)
        part = part.iloc[idx_c]
        tok_c = part["tokens"].tolist()
        joined_c = part["joined"].tolist()
        n_topics = 8
        print(f"  {ch} n={len(part)}")
        nmf = fit_nmf(joined_c, tok_c, n_topics=n_topics)
        lda = fit_lda_sklearn(joined_c, tok_c, n_topics=n_topics)
        for out in (nmf, lda):
            channel_rows.append({
                "channel": ch,
                "n_docs": int(len(part)),
                "method": out["method"],
                "n_topics": n_topics,
                "coherence_cv": out["coherence_cv"],
                "time_sec": out["time_sec"],
            })
        channel_topics[ch] = {
            "NMF": nmf["topics"],
            "LDA": lda["topics"],
            "coherence": {"NMF": nmf["coherence_cv"], "LDA": lda["coherence_cv"]},
        }
        print(f"    NMF={nmf['coherence_cv']:.3f} LDA={lda['coherence_cv']:.3f}")

    cdf = pd.DataFrame(channel_rows)
    if len(cdf):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        pivot = cdf.pivot_table(index="channel", columns="method", values="coherence_cv")
        # preserve top8 order
        pivot = pivot.reindex(top8)
        pivot.plot(kind="bar", ax=ax, color=["#2c5f7c", "#c47b5b"])
        ax.set_title("Coherence C_v по топ-8 каналам")
        ax.set_ylabel("C_v")
        ax.set_xlabel("")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        fig.savefig(FIG / "coherence_by_channel.png", dpi=140)
        plt.close()

    # ---------- topic drift illustration: compare NMF topics 2022-H1 vs 2024-Q1 ----------
    drift_pairs = []
    for a, b in [("2022-H1", "2024-Q1"), ("2021", "2023-Q1"), ("2023-Q1", "2024-Q3")]:
        if a in period_topics and b in period_topics:
            drift_pairs.append({
                "from": a,
                "to": b,
                "topics_from": period_topics[a]["NMF"],
                "topics_to": period_topics[b]["NMF"],
            })

    # save
    def strip_topics(rows):
        out = []
        for r in rows:
            rr = {k: v for k, v in r.items() if k != "topics"}
            # keep short topic preview
            if "topics" in r:
                rr["topics_preview"] = [t[:8] for t in r["topics"][:6]]
            out.append(rr)
        return out

    with (RES / "comparison.json").open("w", encoding="utf-8") as f:
        json.dump(strip_topics(comparison), f, ensure_ascii=False, indent=2)
    with (RES / "comparison_full_topics.json").open("w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    pdf.to_csv(RES / "period_metrics.csv", index=False)
    cdf.to_csv(RES / "channel_metrics.csv", index=False)
    with (RES / "period_topics.json").open("w", encoding="utf-8") as f:
        json.dump(period_topics, f, ensure_ascii=False, indent=2)
    with (RES / "channel_topics.json").open("w", encoding="utf-8") as f:
        json.dump(channel_topics, f, ensure_ascii=False, indent=2)
    with (RES / "drift_pairs.json").open("w", encoding="utf-8") as f:
        json.dump(drift_pairs, f, ensure_ascii=False, indent=2)

    # summary table
    summary = pd.DataFrame(strip_topics(comparison))
    summary.to_csv(RES / "method_comparison.csv", index=False)
    print("\n=== DONE ===")
    print(summary[["method", "n_topics", "coherence_cv", "time_sec"]].to_string(index=False))
    if len(pdf):
        print("\nPeriod mean C_v by method:")
        print(pdf.groupby("method")["coherence_cv"].agg(["mean", "min", "max"]))


if __name__ == "__main__":
    main()
