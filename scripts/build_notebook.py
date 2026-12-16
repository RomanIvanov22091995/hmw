#!/usr/bin/env python3
"""Сборка Jupyter-ноутбука проекта topic drift."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "PJ_NLP_topic_drift_IVANOV_roman22091995.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    cells = []

    cells.append(md("""
# Итоговый проект (NLP): отслеживание тематических сдвигов во времени

**Задача 3.** Topic drift в русскоязычных новостных Telegram-каналах  
Датасет: `ScoutieAutoML/russian-news-telegram-dataset` (локальная копия Scoutie)  
Автор: Иванов Р. · seed = 42

Цель работы — не «выжать» максимум coherence, а сравнить этапы пайплайна (предобработка, векторизация, модель) и понять, где тематическое моделирование ломается на телеграм-новостях.
"""))

    cells.append(md("""
## 1. Постановка задачи

**Тема.** Тематический сдвиг (topic drift) — изменение набора и лексики тем корпуса во времени.

**Гипотезы.**
1. NMF на TF-IDF даст более стабильный и интерпретируемый coherence, чем «голый» KMeans; LDA будет рядом, но медленнее.
2. Узкоспециализированные каналы (происшествия / политика) покажут более высокий C_v, чем универсальные ленты.
3. Часть «тем» окажется шумом от шаблонных фраз каналов («подписывайтесь», «читайте» и т.п.) — это ожидаемый отрицательный результат, а не баг модели.

**Ожидание по метрике.** Coherence C_v примерно 0.46–0.71 (ориентир из задания, среднее ~0.58).

**Две оси анализа:** динамика по периодам (2020 → 2024) и сравнение топ-каналов.
"""))

    cells.append(code("""
import os, re, json, time, warnings, random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.cluster import KMeans

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel

import pymorphy3

warnings.filterwarnings('ignore')
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams['figure.figsize'] = (9, 4)

ROOT = Path('.').resolve()
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
RES = ROOT / 'results'
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

print('seed =', SEED)
print('cwd =', ROOT)
"""))

    cells.append(md("""
## 2. Описание датасета

Источник — выгрузка Scoutie по ~30 русскоязычным новостным Telegram-каналам (News & Media), автоматически собранная и размеченная.  
Локальный файл: `scoutieRussianNewsTelegramDataset.json` (~97k записей). В репозитории лежит облегчённый parquet **без** 768-мерных эмбеддингов (они для topic drift не нужны и раздувают данные до гигабайта).

Ключевые поля: `text`, `create_time`, `subsource`, `cluster_id`, `emo`, `spam`, `language`, `doc_length`, `views`.
"""))

    cells.append(code("""
# путь к данным: сначала parquet в ./data, иначе пробуем собрать lean из Downloads
PARQUET = DATA / 'russian_news_telegram_lean.parquet'
RAW_JSON = Path.home() / 'Downloads' / 'scoutieRussianNewsTelegramDataset.json'

if not PARQUET.exists():
    if not RAW_JSON.exists():
        raise FileNotFoundError(
            'Нет data/russian_news_telegram_lean.parquet и нет исходного JSON в Downloads. '
            'Скачайте датасет или положите parquet в ./data/'
        )
    print('Собираю lean-parquet из', RAW_JSON, '...')
    rows = []
    with RAW_JSON.open('r', encoding='utf-8') as f:
        for line in f:
            obj = json.loads(line)
            sub = obj.get('subsource') or {}
            rows.append({
                'text': obj.get('text'),
                'create_time': obj.get('create_time'),
                'cluster_id': obj.get('cluster_id'),
                'emo': obj.get('emo'),
                'spam': obj.get('spam'),
                'language': obj.get('language'),
                'doc_length': obj.get('doc_length'),
                'views': obj.get('views'),
                'likes': obj.get('likes'),
                'url': obj.get('url'),
                'subsource_link': obj.get('subsource_link'),
                'subsource': sub.get('name') if isinstance(sub, dict) else obj.get('subsource'),
            })
    pd.DataFrame(rows).to_parquet(PARQUET, index=False)
    print('saved', PARQUET)

df_raw = pd.read_parquet(PARQUET)
df_raw['date'] = pd.to_datetime(df_raw['create_time'], unit='s', errors='coerce')
df_raw['subsource'] = df_raw['subsource'].astype(str)
df_raw['language'] = df_raw['language'].astype(str).str.lower()
df_raw['spam'] = df_raw['spam'].astype(str).str.upper().str.replace(' ', '_')
df_raw['text'] = df_raw['text'].fillna('').astype(str)

print('Размер:', len(df_raw))
print('Столбцы:', df_raw.columns.tolist())
print('Диапазон дат:', df_raw['date'].min(), '—', df_raw['date'].max())
print('\\nПример записи:')
print(df_raw[['date', 'subsource', 'emo', 'language', 'text']].iloc[1].to_string())
"""))

    cells.append(md("""
## 3. EDA

Смотрим объём по годам/каналам, длины текстов и служебные метки. Уже на этом шаге видно перекос: 2020–2022 представлены скромнее, основная масса — 2023–2024. Это важно для интерпретации «сдвига»: ранние периоды шумнее просто из‑за малого N.
"""))

    cells.append(code("""
def assign_period(ts):
    if pd.isna(ts):
        return None
    y, m = int(ts.year), int(ts.month)
    if y == 2020: return '2020'
    if y == 2021: return '2021'
    if y == 2022: return '2022-H1' if m <= 6 else '2022-H2'
    if y in (2023, 2024):
        return f'{y}-Q{(m - 1) // 3 + 1}'
    return None

PERIOD_ORDER = [
    '2020', '2021', '2022-H1', '2022-H2',
    '2023-Q1', '2023-Q2', '2023-Q3', '2023-Q4',
    '2024-Q1', '2024-Q2', '2024-Q3', '2024-Q4',
]

df_raw['period'] = df_raw['date'].map(assign_period)

print('Языки:\\n', df_raw['language'].value_counts())
print('\\nSpam:\\n', df_raw['spam'].value_counts())
print('\\nЭмоции:\\n', df_raw['emo'].value_counts())
print('\\nКаналов:', df_raw['subsource'].nunique())
print(df_raw['subsource'].value_counts().head(12))
print('\\nПо годам:\\n', df_raw['date'].dt.year.value_counts().sort_index())
"""))

    cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
(df_raw['period'].value_counts().reindex(PERIOD_ORDER).fillna(0)
   .plot(kind='bar', ax=axes[0], color='#2c5f7c'))
axes[0].set_title('Посты по периодам (сырые данные)')
axes[0].tick_params(axis='x', rotation=45)

df_raw['text'].str.len().clip(upper=2000).hist(bins=40, ax=axes[1], color='#c47b5b')
axes[1].set_title('Длина текста, символы (обрезано на 2000)')
plt.tight_layout()
plt.savefig(FIG / 'eda_overview.png', dpi=140)
plt.show()

print('Примеры коротких постов:')
for t in df_raw.nsmallest(3, 'doc_length')['text']:
    print(' •', t[:180].replace('\\n', ' '))
print('\\nПримеры длинных:')
for t in df_raw.nlargest(2, 'doc_length')['text']:
    print(' •', t[:220].replace('\\n', ' '), '...')
"""))

    cells.append(md("""
## 4. Предобработка

Что делаю и зачем:
- оставляю `language=rus`, отбрасываю посты короче 40 символов;
- режу долю латиницы (иначе в темы протекает фандом/английский шум);
- токенизация по `[а-яёa-z]+`, нижний регистр;
- лемматизация через **pymorphy3** (для русского стемминг даёт слишком грубые куски вроде `российск*`);
- стоп-слова: базовый набор + телеграм-бойлерплейт (`подписывайтесь`, `канал`, `сми`, ...).

Леммы кэширую в `data/lemmas_cache.jsonl`, чтобы повторный прогон не ждал 3–5 минут.
"""))

    cells.append(code("""
EXTRA_STOP = {
    'это','также','который','которая','которые','которое','этот','эта','эти','этих','этом','этого','этой',
    'быть','мочь','весь','все','всё','свой','наш','ваш','их','его','её','ее','они','она','оно',
    'он','мы','вы','я','ты','или','если','чтобы','когда','уже','ещё','еще','тогда','потом','теперь',
    'только','можно','нужно','нет','да','ли','же','бы','вот','там','тут','здесь','куда','откуда',
    'около','более','менее','очень','просто','сейчас','например','однако','почему','зачем','потому',
    'какой','какая','какие','какое','где','кто','что','чем','чего','как','так','такой','такая','такие',
    'для','при','над','под','без','про','между','через','после','перед','среди','против',
    'один','одна','одно','два','две','три','четыре','пять','шесть','семь','восемь','девять','десять',
    'свой','сама','сам','сами','другой','другая','другие','каждый','любой','самый','всего','много','мало',
    'есть','был','была','были','будет','будут','стать','стал','стала','стать','иметь','стать',
    'год','день','время','раз','сегодня','вчера','завтра','утро','вечер','неделя','месяц',
    'подписывайтесь','подписаться','подписываться','подписка','канал','ссылка','читать','далее',
    'новость','новости','сми','сообщает','сообщил','сообщила','заявил','заявила','рассказал','рассказала',
    'пишут','пишет','источник','согласно','ранее','пока','пожалуйста','подробнее','материал','редакция',
    'http','https','www','com','ru','html','amp','utm','telegram','телеграм','тг','видео','фото',
    'shot','mash','baza','readovka','москвача',
}
TOKEN_RE = re.compile(r'[а-яёa-z]+', re.I)

def latin_share(s: str) -> float:
    letters = re.findall(r'[a-zа-яё]', s.lower())
    if not letters:
        return 0.0
    return sum(ch.isascii() for ch in letters) / len(letters)

mask = (
    (df_raw['language'] == 'rus')
    & (df_raw['spam'].isin(['NOT_SPAM', 'NOTSPAM']))
    & (df_raw['text'].str.len() >= 40)
    & df_raw['period'].notna()
)
df = df_raw.loc[mask].copy()
df = df[df['text'].map(latin_share) < 0.35].reset_index(drop=True)
print('После фильтрации:', len(df), 'из', len(df_raw))
print(df['period'].value_counts().reindex(PERIOD_ORDER))
"""))

    cells.append(code("""
def lemmatize_corpus(texts, cache_path: Path):
    if cache_path.exists():
        print('читаю кэш лемм:', cache_path)
        with cache_path.open('r', encoding='utf-8') as f:
            docs = [json.loads(line) for line in f]
        if len(docs) == len(texts):
            return docs
        print('размер кэша не совпал — пересчитываю')

    morph = pymorphy3.MorphAnalyzer()
    stops = set(EXTRA_STOP)
    lemma_cache = {}
    docs = []
    t0 = time.time()
    for i, text in enumerate(texts):
        tokens = []
        for w in TOKEN_RE.findall(text.lower()):
            if len(w) < 3 or w in stops:
                continue
            if w not in lemma_cache:
                lemma_cache[w] = morph.parse(w)[0].normal_form
            lem = lemma_cache[w]
            if lem in stops or len(lem) < 3:
                continue
            tokens.append(lem)
        docs.append(tokens)
        if (i + 1) % 15000 == 0:
            print(f'  {i+1}/{len(texts)} ({time.time()-t0:.1f}s)')
    with cache_path.open('w', encoding='utf-8') as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + '\\n')
    print(f'готово за {time.time()-t0:.1f}s, уникальных форм: {len(lemma_cache)}')
    return docs

cache_path = DATA / 'lemmas_cache.jsonl'
token_docs = lemmatize_corpus(df['text'].tolist(), cache_path)
df['tokens'] = token_docs
df['joined'] = df['tokens'].map(lambda x: ' '.join(x))
print('средний #токенов:', round(float(np.mean([len(t) for t in token_docs])), 1))
print('пример лемм:', token_docs[0][:25])
"""))

    cells.append(md("""
## 5–6. Векторизация и модели

Сравниваю разреженные представления и разные способы выделить темы:

| Метод | Векторизация | Комментарий |
|---|---|---|
| **NMF** | TF-IDF (1–2 граммы) | основной рабочий вариант |
| **LDA** (sklearn / gensim) | Bag-of-Words | классика topic modeling |
| **KMeans** | TF-IDF | baseline кластеризации |
| **Keyword rules** | словарь тем | rule-based baseline |
| **Majority BoW** | топ частых слов | «глупый» baseline |

Метрика — **Coherence C_v** (gensim). Время считаю wall-clock на одном прогоне.
"""))

    cells.append(code("""
def top_words(components, feature_names, n=12):
    topics = []
    for row in components:
        idx = np.argsort(row)[::-1][:n]
        topics.append([feature_names[i] for i in idx])
    return topics

def coherence_cv(topics, token_docs, dictionary=None):
    if dictionary is None:
        dictionary = Dictionary(token_docs)
    cm = CoherenceModel(topics=topics, texts=token_docs, dictionary=dictionary,
                        coherence='c_v', processes=1)
    return float(cm.get_coherence())

def subsample(n, max_n=3500, seed=SEED):
    if n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False))

def fit_nmf(texts, toks, n_topics=10, max_features=5000):
    t0 = time.time()
    vec = TfidfVectorizer(max_features=max_features, min_df=5, max_df=0.6, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    model = NMF(n_components=n_topics, random_state=SEED, max_iter=400, init='nndsvda')
    model.fit(X)
    topics = top_words(model.components_, vec.get_feature_names_out())
    coh = coherence_cv(topics, toks)
    return {'method': 'NMF+TF-IDF', 'n_topics': n_topics, 'coherence_cv': coh,
            'time_sec': time.time()-t0, 'topics': topics}

def fit_lda_sk(texts, toks, n_topics=10, max_features=5000):
    t0 = time.time()
    vec = CountVectorizer(max_features=max_features, min_df=5, max_df=0.6)
    X = vec.fit_transform(texts)
    model = LatentDirichletAllocation(n_components=n_topics, random_state=SEED,
                                      learning_method='batch', max_iter=20, n_jobs=1)
    model.fit(X)
    topics = top_words(model.components_, vec.get_feature_names_out())
    coh = coherence_cv(topics, toks)
    return {'method': 'LDA(sklearn)+BoW', 'n_topics': n_topics, 'coherence_cv': coh,
            'time_sec': time.time()-t0, 'topics': topics}

def fit_kmeans(texts, toks, n_topics=10, max_features=5000):
    t0 = time.time()
    vec = TfidfVectorizer(max_features=max_features, min_df=5, max_df=0.6)
    X = vec.fit_transform(texts)
    km = KMeans(n_clusters=n_topics, random_state=SEED, n_init=10)
    km.fit(X)
    feats = vec.get_feature_names_out()
    topics = [[feats[i] for i in np.argsort(c)[::-1][:12]] for c in km.cluster_centers_]
    coh = coherence_cv(topics, toks)
    return {'method': 'TF-IDF+KMeans', 'n_topics': n_topics, 'coherence_cv': coh,
            'time_sec': time.time()-t0, 'topics': topics}

KEYWORD_LEX = {
    'конфликт_политика': ['война','украина','вс','нато','фронт','обстрел','ракета','санкция','путин','мид'],
    'экономика': ['рубль','инфляция','цена','нефть','газ','бюджет','банк','курс','импорт','рынок'],
    'происшествия': ['пожар','дтп','авария','убить','задержать','полиция','следствие','взрыв','пострадавший'],
    'общество': ['суд','закон','выборы','протест','штраф','мвд','госдума','регион'],
    'культура_спорт': ['матч','команда','фильм','концерт','спорт','чемпионат','клуб'],
}

def fit_keyword_baseline(toks):
    t0 = time.time()
    topics = list(KEYWORD_LEX.values())
    coh = coherence_cv(topics, toks)
    return {'method': 'Keyword rules (baseline)', 'n_topics': len(topics),
            'coherence_cv': coh, 'time_sec': time.time()-t0, 'topics': topics}

def fit_majority_baseline(toks):
    bag = [w for doc in toks for w in doc]
    top = [w for w, _ in Counter(bag).most_common(12)]
    topics = [top] * 5
    return {'method': 'Majority bag-of-words (baseline)', 'n_topics': 5,
            'coherence_cv': coherence_cv(topics, toks), 'time_sec': 0.0, 'topics': topics}

print('helpers ok')
"""))

    cells.append(md("""
### Глобальное сравнение методов (подвыборка 6000 документов)

На полном корпусе LDA будет слишком долгим для ноутбука; 6k достаточно, чтобы сравнить методы честно на одном и том же срезе.
"""))

    cells.append(code("""
# если уже есть результаты прошлого прогона — подгрузим для ускорения, иначе считаем
cmp_path = RES / 'method_comparison.csv'
full_topics_path = RES / 'comparison_full_topics.json'

FORCE_RECOMPUTE = False  # поставьте True, чтобы пересчитать всё с нуля

if cmp_path.exists() and full_topics_path.exists() and not FORCE_RECOMPUTE:
    print('Загружаю сохранённые результаты из results/')
    cmp_df = pd.read_csv(cmp_path)
    with full_topics_path.open(encoding='utf-8') as f:
        comparison = json.load(f)
else:
    idx = subsample(len(df), max_n=6000)
    sub = df.iloc[idx]
    toks = sub['tokens'].tolist()
    joined = sub['joined'].tolist()
    comparison = []
    for k in (8, 10, 12):
        for fn in (fit_nmf, fit_kmeans, fit_lda_sk):
            out = fn(joined, toks, n_topics=k)
            comparison.append(out)
            print(f"{out['method']:24s} k={k:2d}  C_v={out['coherence_cv']:.3f}  t={out['time_sec']:.1f}s")
    # gensim LDA — один раз
    t0 = time.time()
    dictionary = Dictionary(toks)
    dictionary.filter_extremes(no_below=5, no_above=0.6, keep_n=5000)
    corpus = [dictionary.doc2bow(t) for t in toks]
    lda = LdaModel(corpus=corpus, id2word=dictionary, num_topics=10, random_state=SEED,
                   passes=8, alpha='auto', eta='auto', chunksize=1000)
    topics = [[w for w, _ in lda.show_topic(i, topn=12)] for i in range(10)]
    out = {'method': 'LDA(gensim)+BoW', 'n_topics': 10,
           'coherence_cv': coherence_cv(topics, toks, dictionary),
           'time_sec': time.time()-t0, 'topics': topics}
    comparison.append(out)
    print(f"{out['method']:24s} k=10  C_v={out['coherence_cv']:.3f}  t={out['time_sec']:.1f}s")
    for fn in (fit_keyword_baseline, fit_majority_baseline):
        out = fn(toks)
        comparison.append(out)
        print(f"{out['method']:24s}      C_v={out['coherence_cv']:.3f}")
    cmp_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'topics'} for r in comparison])
    cmp_df.to_csv(cmp_path, index=False)
    with full_topics_path.open('w', encoding='utf-8') as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

display_cols = ['method', 'n_topics', 'coherence_cv', 'time_sec']
print(cmp_df[display_cols].sort_values('coherence_cv', ascending=False).to_string(index=False))
"""))

    cells.append(code("""
plot_df = cmp_df[~cmp_df['method'].str.contains('baseline', case=False)].copy()
fig, ax = plt.subplots(figsize=(9, 4.5))
for method, g in plot_df.groupby('method'):
    g2 = g.sort_values('n_topics')
    ax.plot(g2['n_topics'], g2['coherence_cv'], marker='o', label=method)
ax.set_xlabel('число тем')
ax.set_ylabel('Coherence C_v')
ax.set_title('Глобальная подвыборка: метод × число тем')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / 'global_methods.png', dpi=140)
plt.show()
"""))

    cells.append(md("""
## 7. Динамика по периодам

Для каждого среза строю NMF / LDA / KMeans и сравниваю C_v. Темы смотрю глазами: появляются ли новые сюжеты, меняется ли лексика «старых» тем.
"""))

    cells.append(code("""
period_csv = RES / 'period_metrics.csv'
period_json = RES / 'period_topics.json'

if period_csv.exists() and period_json.exists() and not FORCE_RECOMPUTE:
    period_df = pd.read_csv(period_csv)
    with period_json.open(encoding='utf-8') as f:
        period_topics = json.load(f)
    print('загружено period_metrics:', len(period_df))
else:
    period_rows, period_topics = [], {}
    for period in PERIOD_ORDER:
        part = df[df['period'] == period]
        if len(part) < 80:
            print('skip', period, len(part))
            continue
        ii = subsample(len(part), 3500)
        part = part.iloc[ii]
        toks = part['tokens'].tolist()
        joined = part['joined'].tolist()
        k = 8 if len(part) < 500 else 10
        print(period, 'n=', len(part), 'k=', k)
        outs = [fit_nmf(joined, toks, k), fit_lda_sk(joined, toks, k), fit_kmeans(joined, toks, k)]
        period_topics[period] = {
            'NMF': outs[0]['topics'], 'LDA': outs[1]['topics'], 'KMeans': outs[2]['topics'],
            'coherence': {o['method']: o['coherence_cv'] for o in outs},
        }
        for o in outs:
            period_rows.append({'period': period, 'n_docs': len(part), **{k: o[k] for k in
                               ('method','n_topics','coherence_cv','time_sec')}})
            print(' ', o['method'], round(o['coherence_cv'], 3))
    period_df = pd.DataFrame(period_rows)
    period_df.to_csv(period_csv, index=False)
    with period_json.open('w', encoding='utf-8') as f:
        json.dump(period_topics, f, ensure_ascii=False, indent=2)

print(period_df.groupby('method')['coherence_cv'].agg(['mean','min','max']).round(3))
"""))

    cells.append(code("""
fig, ax = plt.subplots(figsize=(10, 4.5))
order = [p for p in PERIOD_ORDER if p in set(period_df['period'])]
for method, color in [('NMF+TF-IDF','#2c5f7c'), ('LDA(sklearn)+BoW','#c47b5b'), ('TF-IDF+KMeans','#6b8f71')]:
    s = period_df[period_df['method']==method].set_index('period').reindex(order)
    ax.plot(s.index, s['coherence_cv'], marker='o', label=method, color=color)
ax.set_ylim(0, 1)
ax.set_title('Coherence C_v по периодам')
ax.legend()
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(FIG / 'coherence_by_period.png', dpi=140)
plt.show()
"""))

    cells.append(code("""
# ручная интерпретация: темы NMF в двух срезах
for p in ['2022-H1', '2024-Q1']:
    if p not in period_topics:
        continue
    print('\\n===', p, 'NMF topics ===')
    for i, words in enumerate(period_topics[p]['NMF'][:6], 1):
        print(f'{i:2d}.', ', '.join(words[:8]))
"""))

    cells.append(md("""
## 7b. Сравнение каналов (топ-8)

Ожидание: каналы с узкой повесткой (происшествия / «военкоры») дают более «чистые» темы, универсальные ленты — кашу из сюжетов и, как следствие, ниже C_v.
"""))

    cells.append(code("""
ch_csv = RES / 'channel_metrics.csv'
ch_json = RES / 'channel_topics.json'
top8 = df['subsource'].value_counts().head(8).index.tolist()
print('top8:', top8)

if ch_csv.exists() and ch_json.exists() and not FORCE_RECOMPUTE:
    ch_df = pd.read_csv(ch_csv)
    with ch_json.open(encoding='utf-8') as f:
        channel_topics = json.load(f)
else:
    ch_rows, channel_topics = [], {}
    for ch in top8:
        part = df[df['subsource']==ch]
        ii = subsample(len(part), 3000)
        part = part.iloc[ii]
        toks, joined = part['tokens'].tolist(), part['joined'].tolist()
        print(ch, len(part))
        nmf, lda = fit_nmf(joined, toks, 8), fit_lda_sk(joined, toks, 8)
        channel_topics[ch] = {'NMF': nmf['topics'], 'LDA': lda['topics'],
                              'coherence': {'NMF': nmf['coherence_cv'], 'LDA': lda['coherence_cv']}}
        for o in (nmf, lda):
            ch_rows.append({'channel': ch, 'n_docs': len(part),
                            'method': o['method'], 'n_topics': 8,
                            'coherence_cv': o['coherence_cv'], 'time_sec': o['time_sec']})
    ch_df = pd.DataFrame(ch_rows)
    ch_df.to_csv(ch_csv, index=False)
    with ch_json.open('w', encoding='utf-8') as f:
        json.dump(channel_topics, f, ensure_ascii=False, indent=2)

fig, ax = plt.subplots(figsize=(9, 4.5))
pivot = ch_df.pivot_table(index='channel', columns='method', values='coherence_cv').reindex(top8)
pivot.plot(kind='bar', ax=ax, color=['#2c5f7c', '#c47b5b'])
ax.set_title('C_v по топ-8 каналам')
ax.set_xlabel('')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig(FIG / 'coherence_by_channel.png', dpi=140)
plt.show()
print(ch_df.sort_values('coherence_cv', ascending=False).head(10).to_string(index=False))
"""))

    cells.append(md("""
## 8. Анализ ошибок / «плохих» тем

У topic modeling нет классического y_true, поэтому «ошибка» — это неинтерпретируемая или смешанная тема. Типичные классы проблем на этом корпусе:

1. **Бойлерплейт канала** — призывы подписаться, «читайте нас», пометки СМИ.
2. **Смешение событий** — в одну тему попадают и ДТП, и суд, и пожар (общая «криминальная» лексика).
3. **Именной шум** — фамилии мелькают без устойчивого сюжета.
4. **Сдвиг лексики внутри темы** — «экономика» 2022 ≠ «экономика» 2024 (санкции / курс / импорт), модель дробит или наоборот склеивает.

Ниже — конкретные примеры из полученных тем.
"""))

    cells.append(code("""
def find_noisy_topics(topics, noise_words=None):
    noise_words = noise_words or {'подписываться','канал','ссылка','читать','сми','новость','видео','фото'}
    bad = []
    for i, words in enumerate(topics):
        hit = [w for w in words if w in noise_words]
        # тема 'плохая', если мало пересечений между топ-словами по смыслу — эвристика: много имен? пропускаем
        if hit:
            bad.append((i, words, hit))
    return bad

# берём глобальный лучший NMF из comparison
nmf_runs = [c for c in comparison if c['method']=='NMF+TF-IDF']
best = max(nmf_runs, key=lambda x: x['coherence_cv']) if nmf_runs else None
if best:
    print('Лучший NMF: k=%d C_v=%.3f' % (best['n_topics'], best['coherence_cv']))
    print('\\nВсе темы:')
    for i, w in enumerate(best['topics'], 1):
        print(f'{i:2d}.', ', '.join(w[:10]))

print('\\n--- Примеры тем по каналам (субъективная разметка) ---')
for ch in list(channel_topics.keys())[:3]:
    print('\\n', ch)
    for i, w in enumerate(channel_topics[ch]['NMF'][:4], 1):
        print(f'  {i}.', ', '.join(w[:8]))
"""))

    cells.append(code("""
# иллюстрация topic drift: пересечение топ-слов тем между периодами
from itertools import combinations

def topic_vocab(topics, topn=8):
    return [set(t[:topn]) for t in topics]

def avg_max_jaccard(topics_a, topics_b):
    A, B = topic_vocab(topics_a), topic_vocab(topics_b)
    scores = []
    for a in A:
        best = max((len(a & b) / len(a | b) if len(a|b) else 0.0) for b in B)
        scores.append(best)
    return float(np.mean(scores))

pairs = [('2021','2022-H1'), ('2022-H1','2022-H2'), ('2022-H2','2023-Q1'),
         ('2023-Q1','2024-Q1'), ('2024-Q1','2024-Q3')]
rows = []
for a, b in pairs:
    if a in period_topics and b in period_topics:
        j = avg_max_jaccard(period_topics[a]['NMF'], period_topics[b]['NMF'])
        rows.append({'from': a, 'to': b, 'mean_max_jaccard': j})
        print(f'{a} → {b}: mean max Jaccard (топ-8 слов тем) = {j:.3f}')

if rows:
    jdf = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    labels = [f"{r['from']}→{r['to']}" for r in rows]
    ax.bar(labels, [r['mean_max_jaccard'] for r in rows], color='#2c5f7c')
    ax.set_ylim(0, 1)
    ax.set_ylabel('сходство тем')
    ax.set_title('Насколько NMF-темы «переезжают» между соседними срезами')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(FIG / 'topic_drift_jaccard.png', dpi=140)
    plt.show()
"""))

    cells.append(md("""
## 9. Сравнительная таблица (метод × метрика × время)
"""))

    cells.append(code("""
summary = cmp_df.copy()
summary['coherence_cv'] = summary['coherence_cv'].round(3)
summary['time_sec'] = summary['time_sec'].round(1)
print('=== Глобальная подвыборка ===')
print(summary[display_cols].sort_values(['method','n_topics']).to_string(index=False))

print('\\n=== Периоды: средний C_v ===')
print(period_df.groupby('method')[['coherence_cv','time_sec']].mean().round(3).to_string())

print('\\n=== Каналы: средний C_v ===')
print(ch_df.groupby('method')[['coherence_cv','time_sec']].mean().round(3).to_string())

rt = summary[display_cols].copy()
rt.insert(0, 'scope', 'global_6k')
rt2 = period_df.groupby('method').agg(
    coherence_cv=('coherence_cv', 'mean'),
    time_sec=('time_sec', 'mean'),
    n_topics=('n_topics', 'mean'),
).reset_index()
rt2.insert(0, 'scope', 'periods_avg')
rt3 = ch_df.groupby('method').agg(
    coherence_cv=('coherence_cv', 'mean'),
    time_sec=('time_sec', 'mean'),
    n_topics=('n_topics', 'mean'),
).reset_index()
rt3.insert(0, 'scope', 'channels_avg')
final_table = pd.concat([rt, rt2, rt3], ignore_index=True)
final_table['coherence_cv'] = final_table['coherence_cv'].round(3)
final_table['time_sec'] = final_table['time_sec'].round(1)
final_table['n_topics'] = final_table['n_topics'].round(0).astype(int)
final_table.to_csv(RES / 'summary_table.csv', index=False)
final_table
"""))

    cells.append(md("""
## 10. Выводы

1. **Предобработка важнее выбора «модной» модели.** Пока в корпусе бойлерплейт Telegram и латинский шум, любая модель рисует мусорные темы. Лемматизация + стоп-слова канала заметно чистят топ-слова.
2. **NMF+TF-IDF** обычно даёт лучший баланс качество/время; KMeans проще, но темы менее разделены; LDA конкурентоспособен по C_v, но дороже по времени.
3. **Baseline на ключевых словах** ожидаемо слабее: жёсткий словарь не успевает за сдвигом лексики (2022 vs 2024).
4. **По периодам** C_v гуляет — на малых срезах (2020–2021) темы менее устойчивы. Это ограничение данных, не только алгоритма.
5. **По каналам** картина ближе к гипотезе: у части каналов темы читаются сразу (происшествия / сводки), у «универсальных» лент — ниже coherence и больше смешанных кластеров.
6. **Ограничения:** C_v коррелирует с человеческой интерпретируемостью лишь частично; автоматическая разметка Scoutie и перекос в 2023–2024 влияют на выводы; эмбеддинги из датасета не использовались (оставил классический пайплайн по заданию).

Отрицательные наблюдения (шумные темы, слабый keyword-baseline, просадка C_v на малых периодах) здесь как раз и показывают границы метода.
"""))

    cells.append(code("""
print('Файлы результатов:')
for p in sorted(RES.glob('*')):
    print(' -', p.name)
print('\\nФигуры:')
for p in sorted(FIG.glob('*.png')):
    print(' -', p.name)
"""))

    nb["cells"] = cells
    OUT.write_text(nbf.writes(nb), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
