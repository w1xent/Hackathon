"""Result browser, publication details, and access to PDF evidence."""

from hashlib import sha256
import streamlit as st

from app.data_access import Corpus, publication_labels
from app.ingest import ERROR_LABELS, EXTRACTION_STAGES, STAGE_LABELS, outcome_from_status
from app.pdf_view import open_pdf, render_page
from app.presentation import (
    ATTEMPT, EXTRACTION, ISSUE, METHOD, NORMALIZATION, SOURCE, empty, facts,
    metric_label, pdf_image, result_value, show, status_chip, status_text, title, value_label,
)
from core.store import Store


PAGE_SIZE = 12
FILTER_PREFIX = "record_filter_"
SOLAR_CONTEXT = {
    "material_class": "Класс материала", "device_type": "Тип прибора",
    "architecture": "Архитектура", "active_area": "Активная площадь", "area_unit": "Единица площади",
    "measurement_type": "Режим измерения", "spectrum": "Спектр", "light_intensity": "Освещённость",
    "intensity_unit": "Единица освещённости", "scan_direction": "Направление развёртки",
    "scan_rate": "Скорость развёртки", "certified": "Сертификация",
    "stability_protocol": "Протокол стабильности",
}
RAG_CONTEXT = {
    "dataset_version": "Версия датасета", "dataset_split": "Разбиение",
    "task_type": "Тип задачи", "protocol_id": "Протокол", "metric_variant": "Вариант метрики",
    "metric_direction": "Направление улучшения", "k": "k", "generator_model": "Модель генерации",
    "retriever_model": "Модель поиска", "sample_size": "Объём выборки",
}


def clear_filters() -> None:
    for key in list(st.session_state):
        if key.startswith(FILTER_PREFIX):
            del st.session_state[key]
    st.session_state.result_offset = 0
    st.session_state.result_key = None
    st.session_state.source_open = False
    st.session_state.result_epoch = st.session_state.get("result_epoch", 0) + 1
    st.session_state.pop("filter_signature", None)


def key_for(*parts) -> str:
    return sha256(repr(parts).encode()).hexdigest()[:18]


def option(label, values, key, *, default_label="Все", hidden=False, captions=None, help=None):
    captions = captions or {}
    if st.session_state.get(key) not in (None, *values):
        del st.session_state[key]
    return st.selectbox(
        label, [None, *values], key=key,
        format_func=lambda value: default_label if value is None else captions.get(value, str(value)),
        label_visibility="collapsed" if hidden else "visible", help=help,
    )


def filters(store: Store, domain: str, corpus: Corpus, publications: list[dict]) -> dict:
    labels = publication_labels(publications)
    selected = st.session_state.get(FILTER_PREFIX + "publication")
    available = store.result_filter_options(domain, corpus.pdf_dir, publication_id=selected)
    search, metric, domain_option, status, issues = st.columns([2.2, 1.2, 1.25, 1.05, 1.25], gap="small")
    query = search.text_input("Поиск по публикации или показателю", key=FILTER_PREFIX + "query",
                              placeholder="Поиск по публикации или показателю", label_visibility="collapsed")
    with metric:
        metric_name = option("Показатель", available["metric_name"], FILTER_PREFIX + "metric",
                             default_label="Все показатели", hidden=True)
    fields = {}
    with domain_option:
        if domain == "solar":
            fields["material_class"] = option("Класс материала", available["material_class"],
                                              FILTER_PREFIX + "material", default_label="Материал: все", hidden=True)
        else:
            fields["dataset_id"] = option("Датасет", available.get("dataset_id", []),
                                           FILTER_PREFIX + "dataset_" + str(selected),
                                           default_label="Датасет: все", hidden=True)
    with status:
        extraction = option("Статус извлечения", list(EXTRACTION), FILTER_PREFIX + "status",
                            default_label="Любой статус", hidden=True,
                            captions={code: label for code, (label, _) in EXTRACTION.items()})
    has_issues = issues.checkbox("Только с замечаниями", key=FILTER_PREFIX + "issues")
    with st.expander("Дополнительные фильтры"):
        published, additional, cutoff = st.columns([2, 1.25, 1])
        with published:
            publication = option("Публикация", list(labels), FILTER_PREFIX + "publication",
                                 captions={key: f"{key} · {value}" for key, value in labels.items()})
        with additional:
            if domain == "solar":
                fields["architecture"] = option("Архитектура", available["architecture"],
                                                FILTER_PREFIX + "architecture")
            else:
                fields["config_id"] = option("Конфигурация", available.get("config_id", []),
                                             FILTER_PREFIX + "config_" + str(selected))
        if domain == "rag":
            with cutoff:
                fields["metric_k"] = option("k", available["metric_k"], FILTER_PREFIX + "k")
            if publication is None:
                st.caption("Чтобы выбрать датасет или конфигурацию, сначала укажи публикацию.")
    return {"query": query, "metric": metric_name, "publication_id": publication,
            "extraction_status": extraction, "has_issues": True if has_issues else None, **fields}


def request_result(publication_id, record_id) -> None:
    clear_filters()
    st.session_state.result_jump = (publication_id, record_id)
    st.session_state.screen = "records"
    st.session_state.record_scope = "Результаты"


def advance_page(amount) -> None:
    st.session_state.result_offset += amount
    st.session_state.result_key = None
    st.session_state.source_open = False
    st.session_state.result_epoch = st.session_state.get("result_epoch", 0) + 1


def results_view(store: Store, domain: str, corpus: Corpus, publications, attempts) -> None:
    scope = st.radio("Данные", ["Результаты", "Публикации"], horizontal=True,
                     key="record_scope", label_visibility="collapsed")
    if scope == "Публикации":
        publications_view(store, domain, corpus, publications, attempts)
        return
    params = filters(store, domain, corpus, publications)
    signature = key_for(corpus, domain, params)
    if st.session_state.get("filter_signature") != signature:
        st.session_state.filter_signature = signature
        st.session_state.result_offset = 0
        st.session_state.result_key = None
        st.session_state.source_open = False
    if jump := st.session_state.pop("result_jump", None):
        st.session_state.result_key = jump
    offset = st.session_state.result_offset
    if st.session_state.get("source_open") and st.session_state.result_key:
        card = store.get_card(domain, *st.session_state.result_key, pdf_dir=corpus.pdf_dir)
        if card:
            left, right = st.columns([2.12, 1], gap="small")
            with left, st.container(key="source_view"):
                preview_source(corpus, card)
            with right, st.container(key="details"):
                result_card(card, domain, attempts, with_button=False)
            return
        st.session_state.result_key = None
        st.session_state.source_open = False
    rows = store.list_results(domain, corpus.pdf_dir, **params, limit=PAGE_SIZE + 1, offset=offset)
    shown = rows[:PAGE_SIZE]
    labels = publication_labels(publications)
    keys = [(row["publication_id"], row["record_id"]) for row in shown]
    left, right = st.columns([2.12, 1], gap="small")
    with left, st.container(key="results"):
        if shown:
            event = st.dataframe(
                [{"ID": row["record_id"], "Публикация": labels.get(row["publication_id"], row["publication_id"]),
                  "Показатель": metric_label(row["fields"]),
                  "Значение": result_value(row["fields"]),
                  "Статус": status_text(EXTRACTION, row["fields"].get("extraction_status"))} for row in shown],
                hide_index=True, row_height=45, on_select="rerun", selection_mode="single-row",
                key="results_" + key_for(signature, offset, keys, st.session_state.get("result_epoch")),
                column_config={"ID": st.column_config.TextColumn(width="small"),
                               "Публикация": st.column_config.TextColumn(width="medium"),
                               "Показатель": st.column_config.TextColumn(width="small")},
            )
            if event.selection.rows and 0 <= event.selection.rows[0] < len(keys):
                st.session_state.result_key = keys[event.selection.rows[0]]
        elif offset:
            st.info("На этой странице больше нет результатов.")
        else:
            st.info("По этим условиям результатов нет.")
            st.button("Сбросить фильтры", on_click=clear_filters, key="clear_filters")
        if offset or len(rows) > PAGE_SIZE:
            previous, current, following = st.columns([1, 1, 1])
            previous.button("Назад", key="records_prev", disabled=offset == 0,
                            on_click=advance_page, args=(-PAGE_SIZE,))
            current.caption(f"Страница {offset // PAGE_SIZE + 1}")
            following.button("Далее", key="records_next", disabled=len(rows) <= PAGE_SIZE,
                             on_click=advance_page, args=(PAGE_SIZE,))
    with right, st.container(key="details"):
        selected_key = st.session_state.result_key
        card = store.get_card(domain, *selected_key, pdf_dir=corpus.pdf_dir) if selected_key else None
        if card:
            result_card(card, domain, attempts)
        else:
            empty("Выбери запись в таблице, чтобы увидеть карточку и источник")


def publications_view(store: Store, domain: str, corpus: Corpus, publications, attempts) -> None:
    by_id = {row["publication_id"]: row for row in publications}
    ids = sorted(by_id.keys() | attempts.keys())
    left, right = st.columns([2.12, 1], gap="small")
    with left, st.container(key="results"):
        if not ids:
            st.info("В этом корпусе пока нет публикаций.")
            return
        event = st.dataframe(
            [{"ID": pid, "Публикация": by_id.get(pid, {}).get("fields", {}).get("title") or pid,
              "Обработка": ("Неполный прогон" if attempts.get(pid, {}).get("incomplete")
                            else status_text(ATTEMPT, attempts.get(pid, {}).get("status"))),
              "Отбор": scope_label(by_id.get(pid, {}).get("fields", {}).get("in_scope"))} for pid in ids],
            hide_index=True, row_height=45, on_select="rerun", selection_mode="single-row",
            key="publications_" + key_for(domain, corpus, ids),
        )
    with right, st.container(key="details"):
        if event.selection.rows and 0 <= event.selection.rows[0] < len(ids):
            st.session_state.publication_focus = ids[event.selection.rows[0]]
        pid = st.session_state.get("publication_focus")
        if pid not in ids:
            empty("Выбери публикацию, чтобы увидеть решение об отборе")
            return
        row = by_id.get(pid, {})
        fields = row.get("fields", {})
        title(fields.get("title") or pid)
        facts([("ID", pid), ("Год", fields.get("year")), ("DOI", fields.get("DOI") or fields.get("doi")),
               ("Авторы", fields.get("authors")), ("Отбор", scope_label(fields.get("in_scope")))])
        attempt = attempts.get(pid, {})
        if attempt:
            outcome = outcome_from_status(attempt)
            if outcome.status == "incomplete":
                st.warning("Неполный прогон")
            else:
                st.html(status_chip(ATTEMPT, outcome.status))
            if outcome.status in {"failed", "incomplete"}:
                facts([("Этап", STAGE_LABELS.get(outcome.stage)), ("Шаг", EXTRACTION_STAGES.get(outcome.step)),
                       ("Часть", outcome.part)])
                st.text(ERROR_LABELS.get(outcome.error_code) or outcome.error_code or outcome.message)
        review_reason = attempt.get("message") if attempt.get("status") == "needs_review" else None
        for message in filter(None, dict.fromkeys((fields.get("exclusion_reason"),
                                                   fields.get("review_reason"), review_reason))):
            st.text(message)
        related = store.list_issues(domain, pid, pdf_dir=corpus.pdf_dir)
        for issue in related:
            st.html(status_chip(ISSUE, issue["status"]))
            st.text(issue["description"])


def scope_label(value):
    return {True: "Включена", False: "Исключена"}.get(value, "Решение не указано")


def result_card(card: dict, domain: str, attempts: dict, *, with_button=True) -> None:
    fields = card["fields"]
    title(metric_label(fields))
    st.caption(f'{card["publication_id"]} · {card["record_id"]}')
    st.text(card["publication"].get("title") or card["publication_id"])
    facts([
        ("Исходное", value_label(fields.get("raw_value"), fields.get("raw_unit"))),
        ("Нормализованное", value_label(fields.get("normalized_value"), fields.get("normalized_unit"))),
        *[(label, fields.get(field)) for label, field in [
            ("Агрегация", "aggregation"), ("Разброс", "spread_value"), ("Происхождение", "result_origin"),
            ("Цитируемая публикация", "cited_publication_id"),
        ] if fields.get(field) is not None],
    ])
    chips = [status_chip(EXTRACTION, fields.get("extraction_status"))]
    if fields.get("normalization_status") is not None:
        chips.append(status_chip(NORMALIZATION, fields["normalization_status"]))
    attempt = attempts.get(card["publication_id"], {})
    if attempt.get("status") is not None:
        chips.append(status_chip(ATTEMPT, attempt["status"]))
    st.html(" ".join(chips))
    if fields.get("normalization_note"):
        st.text(fields["normalization_note"])
    with st.expander("Условия и связанные сущности"):
        context = {}
        for entity in card["entities"].values():
            context.update(entity)
        context.update(fields)
        context.update(fields.get("validation_context") or {})
        labels = SOLAR_CONTEXT if domain == "solar" else RAG_CONTEXT
        if domain == "rag":
            context.setdefault("k", fields.get("metric_k"))
            facts([("Датасет", context.get("dataset_name") or fields.get("dataset_id")),
                   ("Конфигурация", context.get("rag_variant") or fields.get("config_id")),
                   ("Эксперимент", fields.get("experiment_id"))])
        else:
            facts([("Материал", context.get("material_name_raw") or fields.get("material_id")),
                   ("Прибор", context.get("device_label") or fields.get("device_id")),
                   ("Измерение", fields.get("measurement_id"))])
        facts((label, context.get(field)) for field, label in labels.items())
        if card["entities"]:
            st.json(card["entities"], expanded=False)
    sources = card["sources"]
    if sources and with_button:
        first = sources[0]
        title("Источник", 3)
        st.html(status_chip(SOURCE, first.get("status")))
        if first.get("fragment"):
            st.text(first["fragment"])
        if st.button("Открыть PDF", icon=":material/picture_as_pdf:", type="primary", key="open_pdf"):
            st.session_state.source_open = True
            st.rerun()
    elif not sources:
        st.caption("Источник не указан.")
    if card["issues"]:
        with st.expander(f'Замечания · {len(card["issues"])}'):
            for issue in card["issues"]:
                st.html(status_chip(ISSUE, issue["status"]))
                st.text(issue["description"])


def preview_source(corpus: Corpus, card: dict) -> None:
    if st.button("К записи", icon=":material/arrow_back:", key="close_pdf"):
        st.session_state.source_open = False
        st.rerun()
    sources = card["sources"]
    if not sources:
        st.info("У результата нет источника.")
        return
    record_key = key_for(corpus, card["publication_id"], card["record_id"])
    choice = st.selectbox("Источник", range(len(sources)), key="source_choice_" + record_key,
                          format_func=lambda index: f"{index + 1} · стр. {show(sources[index].get('page'))}")
    source = sources[choice]
    st.html(status_chip(SOURCE, source.get("status")))
    facts([("Метод", METHOD.get(source.get("method"))),
           *[(label, source.get(name)) for label, name in (
               ("Раздел", "section"), ("Таблица", "table"), ("Рисунок", "figure")
           ) if source.get(name)]])
    if source.get("fragment"):
        st.text(source["fragment"])
    if source.get("status") == "visual_only":
        st.info("Найдена область. Значение требует ручной сверки.")
    if source.get("reasons"):
        st.caption("Причины проверки: " + ", ".join(source["reasons"]))
    try:
        path = corpus.pdf_for(card["pdf_path"], card["pdf_sha256"])
        with open_pdf(path) as document:
            recorded_page = source.get("page")
            if recorded_page is None or not 1 <= recorded_page <= document.page_count:
                st.info("Страница источника не указана или недоступна. Открой нужную страницу вручную.")
            default_page = recorded_page if recorded_page and 1 <= recorded_page <= document.page_count else 1
            page_col, zoom_col = st.columns([1, 2])
            page = page_col.number_input("Страница PDF", 1, document.page_count, default_page,
                                         key=f"pdf_page_{record_key}_{choice}")
            zoom = zoom_col.slider("Ширина страницы, %", 50, 175, 100, 25, key="pdf_zoom_" + record_key)
            geometry = next((item for item in card["pages"] if item["number"] == page), None)
            image, highlights = render_page(document, page, source, geometry)
    except (ValueError, OSError, RuntimeError) as error:
        st.warning(str(error))
        return
    if page == recorded_page:
        if not highlights:
            st.caption("Координаты подсветки недоступны. Сверь фрагмент вручную.")
        elif source.get("bbox_precision") == "approximate" or not source.get("bbox_exact"):
            st.caption("Подсветка приблизительная.")
    names = {"bboxes": "цитата · оранжевый", "value_bboxes": "число · розовый", "region": "область · синий"}
    if highlights:
        st.caption(" · ".join(name for key, name in names.items() if key in highlights))
    pdf_image(image, f"{zoom}%", page)
