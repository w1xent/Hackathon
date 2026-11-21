"""Upload preview, review queue, comparison and CSV export."""

from hashlib import sha256
from pathlib import Path
import sqlite3

import streamlit as st

from app.data_access import Corpus, comparison_input, make_export, publication_labels
from app.pdf_view import open_pdf, render_page
from app.presentation import (
    ISSUE, SEVERITY, empty, facts, metric_label, pdf_image, result_value, status_chip, status_text, title,
)
from app.records import key_for, option, request_result, result_card


REASON_LABELS = {
    "missing_context": "Отсутствует обязательное условие",
    "different_context": "Условия различаются",
    "different_metric": "Разные метрики",
    "outside_comparison_protocol": "Условие вне протокола сопоставления",
    "outside_scale": "Значение вне допустимой шкалы",
    "incompatible_units": "Несовместимые единицы",
    "publication_scoped_identifiers": "Идентификаторы действуют только внутри одной публикации",
    "invalid_k": "Некорректный k",
    "invalid_area": "Некорректная площадь",
}


def corpus_issues(store, domain, corpus, publications):
    return [
        {"publication_id": row["publication_id"], **issue}
        for row in publications
        for issue in store.list_issues(domain, row["publication_id"], pdf_dir=corpus.pdf_dir)
    ]


def issues_view(issues: list[dict], labels: dict, corpus: Corpus, domain: str) -> None:
    a, b, c, d = st.columns(4, gap="small")
    with a:
        publication = option("Публикация", sorted({row["publication_id"] for row in issues}),
                             "issue_publication", captions=labels)
    with b:
        rule = option("Правило", sorted({row["check_name"] for row in issues}), "issue_rule")
    with c:
        severity = option("Серьёзность", list(SEVERITY), "issue_severity", captions=SEVERITY)
    with d:
        status = option("Исход", list(ISSUE), "issue_status",
                        captions={code: label for code, (label, _) in ISSUE.items()})
    filtered = [
        issue for issue in issues
        if (publication is None or issue["publication_id"] == publication)
        and (rule is None or issue["check_name"] == rule)
        and (severity is None or issue["severity"] == severity)
        and (status is None or issue["status"] == status)
    ]
    left, right = st.columns([2.12, 1], gap="small")
    with left, st.container(key="results"):
        if not filtered:
            st.info("По этим условиям замечаний нет.")
            return
        ids = [(row["publication_id"], row["issue_id"]) for row in filtered]
        event = st.dataframe(
            [{"Публикация": labels.get(row["publication_id"], row["publication_id"]),
              "Правило": row["check_name"], "Серьёзность": SEVERITY.get(row["severity"], row["severity"]),
              "Исход": status_text(ISSUE, row["status"])} for row in filtered], hide_index=True,
            on_select="rerun", selection_mode="single-row", row_height=42,
            key="issue_table_" + key_for(corpus, domain, ids),
        )
    with right, st.container(key="details"):
        if not event.selection.rows or not 0 <= event.selection.rows[0] < len(filtered):
            empty("Выбери замечание, чтобы увидеть причину и связанные записи")
            return
        issue = filtered[event.selection.rows[0]]
        title(issue["check_name"])
        st.html(status_chip(ISSUE, issue["status"]))
        st.caption(issue["publication_id"])
        st.text(issue["description"])
        if issue["details"]:
            with st.expander("Диагностика правила"):
                st.json(issue["details"], expanded=True)
        for result_id in issue["record_ids"]:
            st.button(f"Открыть запись {result_id}", on_click=request_result,
                      args=(issue["publication_id"], result_id), key=f"issue_open_{result_id}")
        if not issue["record_ids"]:
            st.caption("Замечание относится к публикации целиком.")
        if issue["sources"]:
            with st.expander("Сведения об источниках"):
                for source in issue["sources"]:
                    facts([("Страница", source.get("page")), ("Фрагмент", source.get("fragment"))])


def select_comparison_card(store, domain, corpus, labels, side, attempts):
    title(f"Запись {side}")
    publication = option("Публикация", list(labels), f"match_publication_{side}",
                         captions={key: f"{key} · {value}" for key, value in labels.items()})
    if publication is None:
        return None
    query = st.text_input("Показатель", placeholder="Уточни показатель, если список длинный",
                          key=f"match_search_{side}")
    rows = store.list_results(domain, corpus.pdf_dir, publication_id=publication, query=query, limit=101)
    choices = {row["record_id"]: f'{row["record_id"]} · {metric_label(row["fields"])}'
               f' · {result_value(row["fields"])}' for row in rows[:100]}
    if len(rows) > 100:
        st.caption("Показаны первые 100 записей. Уточни показатель.")
    picked = option("Результат", list(choices), f"match_result_{side}_{key_for(publication, query)}",
                    default_label="Выбрать результат", captions=choices)
    if picked is None:
        return None
    card = store.get_card(domain, publication, picked, pdf_dir=corpus.pdf_dir)
    if card:
        result_card(card, domain, attempts, with_button=False)
        st.button("К записи и PDF", key=f"open_match_{side}", on_click=request_result,
                  args=(publication, picked))
    return card


def comparison_view(store, domain, corpus, publications, attempts) -> None:
    from core.compare import compare_records

    labels = publication_labels(publications)
    left, right = st.columns(2, gap="small")
    with left, st.container(key="match_left"):
        a = select_comparison_card(store, domain, corpus, labels, "A", attempts)
    with right, st.container(key="match_right"):
        b = select_comparison_card(store, domain, corpus, labels, "B", attempts)
    if a is None or b is None:
        return
    if (a["publication_id"], a["record_id"]) == (b["publication_id"], b["record_id"]):
        st.info("Выбери две разные записи.")
        return
    decision = compare_records(comparison_input(a), comparison_input(b), domain)
    if decision["comparable"]:
        st.success("Результаты сопоставимы.")
    else:
        st.warning("Результаты несопоставимы.")
        for reason in decision["reasons"]:
            code = reason["reason"]
            facts([(reason["field"], REASON_LABELS.get(code, code)),
                   *[(label, reason[key]) for key, label in (
                       ("left", "Запись A"), ("right", "Запись B"), ("message", "Подробности")
                   ) if key in reason]])


def export_panel(store, domain, corpus, publications) -> None:
    labels = publication_labels(publications)
    with st.expander("Выгрузка CSV", expanded=True):
        scope = st.radio("Объём выгрузки", ["Весь корпус", "Выбранные публикации"], horizontal=True)
        selected = None
        if scope == "Выбранные публикации":
            selected = st.multiselect("Публикации", list(labels),
                                      format_func=lambda pid: f"{pid} · {labels[pid]}", key="export_selected")
        st.caption("В ZIP будут семь CSV выбранного домена.")
        signature = (domain, corpus, tuple(sorted(selected)) if selected is not None else None)
        if st.button("Сформировать ZIP", type="primary", key="create_zip"):
            try:
                with st.spinner("Проверяем публикации и формируем CSV…"):
                    archive, counts = make_export(store, domain, corpus, selected)
            except (ValueError, OSError, sqlite3.Error) as error:
                st.error(str(error))
            else:
                st.session_state.last_export = signature, archive, counts
        previous = st.session_state.get("last_export")
        if previous and previous[0] == signature:
            _, archive, counts = previous
            facts([(f"{table}.csv", count) for table, count in counts.items()])
            st.download_button("Скачать ZIP", data=archive, file_name=f"sciextract-{domain}.zip",
                               mime="application/zip", key="get_zip")


def upload_view() -> None:
    left, right = st.columns([2.12, 1], gap="small")
    with left, st.container(key="upload"):
        title("Файл публикации")
        revision = st.session_state.get("upload_revision", 0)
        upload = st.file_uploader("Перетащи PDF сюда или выбери файл на компьютере",
                                  type=["pdf"], key=f"pdf_upload_{revision}")
        if upload is not None:
            st.html('<span class="se-upload-selected" hidden></span>')
            upload_preview(upload)
    with right, st.container(key="next_steps"):
        title("После обработки")
        st.html("""
        <div class="se-step"><span class="se-step-icon" aria-hidden="true">▤</span>
          <div><b>Извлечение данных</b><span class="se-muted">Показатели и условия из статьи</span></div></div>
        <div class="se-step"><span class="se-step-icon" aria-hidden="true">◇</span>
          <div><b>Проверка значений</b><span class="se-muted">Замечания по правилам проекта</span></div></div>
        <div class="se-step"><span class="se-step-icon" aria-hidden="true">▦</span>
          <div><b>Просмотр записей</b><span class="se-muted">Результаты и фрагменты источника</span></div></div>
        """)


def upload_preview(upload) -> None:
    data = upload.getvalue()
    key = "upload_page_" + sha256(data).hexdigest()[:18]
    try:
        with open_pdf(data) as document:
            title(Path(upload.name).name, 3)
            st.caption(f"PDF · {len(data) / (1024 * 1024):.2f} МБ · страниц: {document.page_count}")
            title("Предпросмотр", 3)
            page = st.number_input("Страница предпросмотра", 1, document.page_count, key=key)
            image, _ = render_page(document, page)
    except (ValueError, RuntimeError) as error:
        st.error(str(error))
    else:
        pdf_image(image, "235px", page)
    if st.button("Убрать файл", icon=":material/delete:", key="upload_remove"):
        st.session_state.upload_revision = st.session_state.get("upload_revision", 0) + 1
        st.rerun()
    st.caption("Здесь доступен предпросмотр. Новый файл обрабатывается через CLI проекта.")
