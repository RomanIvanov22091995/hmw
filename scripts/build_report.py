#!/usr/bin/env python3
"""Аналитический отчёт 2–4 стр. (docx + pdf через текст)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
OUT = ROOT / "report_topic_drift_IVANOV.docx"


def set_style(doc: Document):
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    pf = style.paragraph_format
    pf.space_after = Pt(6)
    pf.line_spacing = 1.15


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Times New Roman"
    return h


def p(doc, text, bold=False):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = bold
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    para.paragraph_format.first_line_indent = Cm(1.25)
    return para


def main():
    cmp = pd.read_csv(RES / "method_comparison.csv")
    period = pd.read_csv(RES / "period_metrics.csv")
    channel = pd.read_csv(RES / "channel_metrics.csv")
    with (RES / "period_topics.json").open(encoding="utf-8") as f:
        period_topics = json.load(f)
    with (RES / "eda_summary.json").open(encoding="utf-8") as f:
        eda = json.load(f)

    nmf_mean = period.groupby("method")["coherence_cv"].mean()
    ch_mean = channel.groupby("method")["coherence_cv"].mean()

    best_global = cmp.sort_values("coherence_cv", ascending=False).iloc[0]
    nmf_period_mean = float(nmf_mean.get("NMF+TF-IDF", float("nan")))
    lda_period_mean = float(nmf_mean.get("LDA(sklearn)+BoW", float("nan")))
    km_period_mean = float(nmf_mean.get("TF-IDF+KMeans", float("nan")))

    doc = Document()
    set_style(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run(
        "Аналитический отчёт\n"
        "Отслеживание тематических сдвигов в новостных Telegram-каналах"
    )
    r.bold = True
    r.font.size = Pt(14)
    r.font.name = "Times New Roman"

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    mr = meta.add_run(
        "Итоговый проект по NLP · Задача 3 (topic drift)\n"
        "Иванов Р. · seed = 42"
    )
    mr.font.size = Pt(11)
    mr.font.name = "Times New Roman"

    add_heading(doc, "1. Цель и гипотезы", 1)
    p(
        doc,
        "Смотрю тематический сдвиг (topic drift) в корпусе русскоязычных "
        "новостных Telegram-каналов за 2020–2024 гг. Задача не в том, чтобы "
        "выжать максимум метрики, а чтобы сравнить этапы пайплайна: что даёт "
        "предобработка, чем TF-IDF отличается от BoW и где NMF/LDA/KMeans "
        "расходятся по смыслу тем.",
    )
    p(
        doc,
        "Гипотезы. (1) NMF на TF-IDF устойчивее и быстрее LDA/KMeans на этом корпусе. "
        "(2) Каналы с узкой повесткой дают более высокий C_v, чем универсальные ленты. "
        "(3) Без очистки бойлерплейта («подписывайтесь», служебные слова) темы "
        "засоряются — это ожидаемый источник отрицательного результата.",
    )
    p(
        doc,
        f"Ориентир задания: C_v ≈ 0.46–0.71 (среднее около 0.58). "
        f"По периодам среднее для NMF получилось {nmf_period_mean:.2f}, "
        f"для KMeans {km_period_mean:.2f}, для LDA {lda_period_mean:.2f}.",
    )

    add_heading(doc, "2. Данные", 1)
    p(
        doc,
        f"Источник — датасет Scoutie / ScoutieAutoML russian-news-telegram-dataset. "
        f"В сыром виде {eda['n_raw']} записей, после фильтрации "
        f"(русский язык, длина ≥ 40 символов, доля латиницы < 0.35) — "
        f"{eda['n_filtered']} документов. Диапазон дат: {eda['date_min'][:10]} — "
        f"{eda['date_max'][:10]}. Каналов в выборке: {eda['n_channels']}.",
    )
    p(
        doc,
        "Важная особенность корпуса: 2020–2022 представлены заметно слабее, чем "
        "2023–2024. Поэтому ранние срезы шумнее не только из‑за «другой повестки», "
        "но и из‑за малого числа документов. Разметка эмоций почти целиком нейтральна "
        "и для topic drift почти не использовалась.",
    )

    add_heading(doc, "3. Пайплайн", 1)
    p(
        doc,
        "Предобработка: токенизация по буквам, лемматизация pymorphy3, расширенный "
        "список стоп-слов (включая телеграм-шаблоны). Векторизация: TF-IDF (слова и "
        "биграммы) для NMF/KMeans и Bag-of-Words для LDA. Модели: NMF, LDA (sklearn и "
        "gensim), TF-IDF+KMeans. Baseline: majority bag-of-words и правила по "
        "ключевым словам (война/экономика/происшествия/…). Метрика — C_v (gensim), "
        "плюс ручной разбор топ-слов тем.",
    )

    add_heading(doc, "4. Результаты", 1)
    kw = cmp[cmp["method"].str.contains("Keyword", case=False)]["coherence_cv"]
    maj = cmp[cmp["method"].str.contains("Majority", case=False)]["coherence_cv"]
    kw_v = float(kw.iloc[0]) if len(kw) else float("nan")
    maj_v = float(maj.iloc[0]) if len(maj) else float("nan")
    p(
        doc,
        f"На глобальной подвыборке 6000 документов лучший прогон: "
        f"{best_global['method']} (k={int(best_global['n_topics'])}), "
        f"C_v={best_global['coherence_cv']:.3f}, "
        f"время ≈ {best_global['time_sec']:.1f} с. "
        f"Keyword-baseline слабее ({kw_v:.2f}), majority ещё показательнее "
        f"«пустой» силы частых слов ({maj_v:.2f}): жёсткий словарь не успевает "
        f"за сдвигом лексики, а мешок самых частых токенов темы не разделяет.",
    )
    p(
        doc,
        "По периодам NMF стабильно выше LDA. Пики C_v приходятся на 2022 (H1/H2), "
        "где повестка более однородная (военно-политический блок). В 2023–2024 "
        "корпус пестрее, и coherence чуть проседает — темы дробятся между "
        "происшествиями, экономикой и международной повесткой.",
    )
    p(
        doc,
        f"По топ-8 каналам средний C_v для NMF ≈ {float(ch_mean.get('NMF+TF-IDF', float('nan'))):.2f}, "
        f"для LDA ≈ {float(ch_mean.get('LDA(sklearn)+BoW', float('nan'))):.2f}. "
        f"У «Два майора», Varlamov News и Mash темы читаются проще; у смешанных лент "
        f"чаще всплывают служебные и «склеенные» кластеры.",
    )

    # short topic examples
    for period in ("2022-H1", "2024-Q1"):
        if period in period_topics:
            topics = period_topics[period]["NMF"][:3]
            lines = "; ".join(
                f"[{i+1}] " + ", ".join(t[:6]) for i, t in enumerate(topics)
            )
            p(doc, f"Примеры тем NMF ({period}): {lines}.")

    add_heading(doc, "5. Ошибки и границы метода", 1)
    p(
        doc,
        "Классического y_true здесь нет, поэтому «ошибка» — неинтерпретируемая тема. "
        "Типичные случаи: (1) бойлерплейт канала, если стоп-слова недочищены; "
        "(2) склейка происшествий разного типа в один кластер; "
        "(3) именной шум без устойчивого сюжета; "
        "(4) лексический дрейф внутри одной «логической» темы "
        "(экономика-2022 ≠ экономика-2024). C_v полезен как фильтр совсем плохих "
        "моделей, но высокая оценка не гарантирует, что тема «про одно и то же».",
    )

    add_heading(doc, "6. Выводы", 1)
    p(
        doc,
        "Коротко по итогам. Предобработка на телеграм-новостях важнее выбора "
        "числа тем: пока в топе «что/как/подписывайтесь», любая модель врёт. "
        "NMF+TF-IDF оказался самым удобным рабочим вариантом — выше средний C_v "
        "и заметно быстрее LDA. KMeans годится как быстрый baseline, но темы "
        "часто слипаются. Словарные правила быстро устаревают: в 2022 и 2024 "
        "одна и та же «военная» повестка описывается разными словами "
        "(переговоры / Минобороны vs Курская область / FPV / «Архангел»). "
        "Ограничения честные: перекос корпуса в 2023–2024, субъективность "
        "интерпретации и то, что C_v не равен «понятности для человека». "
        "Слабый keyword-baseline и шумные темы — не провал работы, а граница метода.",
    )

    # optional figures note
    p(
        doc,
        "Иллюстрации (распределения по периодам/каналам, графики C_v) приведены в "
        "Jupyter-ноутбуке и в каталоге figures/.",
        bold=False,
    )

    doc.save(OUT)
    print("wrote", OUT)

    # plain text twin for quick reading / PDF conversion fallback
    txt = ROOT / "report_topic_drift_IVANOV.txt"
    parts = []
    for para in doc.paragraphs:
        parts.append(para.text)
    txt.write_text("\n".join(parts), encoding="utf-8")
    print("wrote", txt)


if __name__ == "__main__":
    main()
