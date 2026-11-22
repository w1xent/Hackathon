"""Upload preview, review queue, comparison and CSV export."""

from pathlib import Path
import sqlite3

import streamlit as st

from app.data_access import Corpus, comparison_input, make_export, publication_labels
from app.ingest import (
    ERROR_LABELS, STAGE_LABELS, UploadQueue, configured_engine, recorded_outcome,
    save_engine_key, upload_id, upload_root,
)
from app.pdf_view import open_pdf, render_page
from app.presentation import (
    DOMAINS, ISSUE, SEVERITY, empty, facts, metric_label, pdf_image, result_value, status_chip,
    status_text, title,
)
from app.records import key_for, option, request_result, result_card
from core.export import attempt_exportable
from core.pipeline import select_pdfs
from core.tesseract import available as tesseract_available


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


def export_panel(store, domain, corpus, publications, attempts) -> None:
    labels = publication_labels(publications)
    try:
        pdfs = select_pdfs(corpus.pdf_dir)
    except (ValueError, OSError):
        pdfs = []
    ready = [path.stem for path in pdfs if path.stem in labels and attempt_exportable(attempts.get(path.stem))]
    with st.expander("Выгрузка CSV", expanded=True):
        scope = st.radio("Объём выгрузки", ["Весь корпус", "Выбранные публикации"], horizontal=True)
        selected = ready
        blocked = not ready or len(ready) != len(pdfs)
        if blocked and scope == "Весь корпус":
            st.warning("Выгрузка всего корпуса недоступна. Заверши обработку всех PDF или выбери готовые публикации.")
        if scope == "Выбранные публикации":
            selected = st.multiselect("Публикации", ready,
                                      format_func=lambda pid: f"{pid} · {labels[pid]}", key="export_selected")
            blocked = not selected
        st.caption("В ZIP будут семь CSV выбранного домена.")
        signature = (domain, corpus, scope, tuple((pid, attempts[pid]["finished_at"]) for pid in sorted(selected)))
        if st.button("Сформировать ZIP", type="primary", key="create_zip", disabled=blocked):
            st.session_state.pop("last_export", None)
            review = []
            try:
                with st.spinner("Проверяем публикации и формируем CSV…"):
                    archive, counts = make_export(store, domain, corpus,
                                                  None if scope == "Весь корпус" else selected, review=review)
            except (ValueError, OSError, sqlite3.Error) as error:
                st.error(str(error))
            else:
                st.session_state.last_export = signature, archive, counts, review
        previous = st.session_state.get("last_export")
        if not blocked and previous and previous[0] == signature:
            _, archive, counts, review = previous
            skipped = sum(item["table"] == "results" for item in review)
            if skipped:
                st.warning(f"Записей со спорным источником вне CSV: {skipped}. Они доступны в разделе «Записи».")
            facts([(f"{table}.csv", count) for table, count in counts.items()])
            st.download_button("Скачать ZIP", data=archive, file_name=f"sciextract-{domain}.zip",
                               mime="application/zip", key="get_zip")


@st.cache_resource
def upload_queue():
    try:
        engine = configured_engine()
    except ValueError as error:
        return UploadQueue(upload_root(), engine=None), str(error)
    return UploadQueue(upload_root(), engine=engine), None


def upload_view(domain, open_corpus) -> None:
    queue, configuration_error = upload_queue()
    corpus = queue.corpus(domain)
    job = queue.latest(domain)
    running = job is not None and not job.future.done()
    publication_id, outcome = None, None
    left, right = st.columns([2.12, 1], gap="small")
    with left, st.container(key="upload"):
        saved_key = f"saved_pdf_{domain}"
        selected = select_pdf()
        if selected and st.button("Сохранить PDF", type="primary", icon=":material/save:", key="save_upload"):
            name, data = selected
            try:
                saved = queue.save(domain, name, data)
            except (OSError, ValueError) as error:
                st.error(f"Не удалось сохранить PDF. {error}")
            else:
                st.session_state[saved_key] = saved.publication_id
                st.success("PDF сохранён в корпусе загрузок.")
        if configuration_error:
            st.warning(configuration_error)
        if queue.engine is None:
            st.info("Не найден движок обработки. Распакуй весь архив SciExtract вместе с папкой engine.")
        elif queue.engine.settings is not None:
            with st.expander("Ключ API KIE", expanded=not queue.engine.settings.is_file()):
                with st.form("kie_settings", clear_on_submit=True):
                    key = st.text_input("Ключ KIE", type="password")
                    if st.form_submit_button("Сохранить ключ KIE"):
                        try:
                            save_engine_key(queue.engine, key)
                        except ValueError as error:
                            st.error(str(error))
                        except OSError:
                            st.error("Не удалось сохранить ключ в папке приложения пользователя.")
                        else:
                            st.success("Ключ KIE сохранён на этом компьютере.")
        if queue.engine is not None:
            if queue.engine.settings is not None and queue.engine.python.with_name("models").is_dir():
                st.caption("Модели Docling и RapidOCR входят в комплект. Первый разбор может занять несколько минут.")
            else:
                st.caption("Первый разбор может занять несколько минут, пока загружаются модели Docling и RapidOCR.")
            if not tesseract_available():
                st.info("Tesseract не найден. RapidOCR распознаёт текст сканов. Для дополнительной проверки цитат "
                        "установи Tesseract с английской языковой моделью и перезапусти SciExtract.")
        saved_files = {item.publication_id: item for item in queue.saved(domain)}
        if saved_files:
            title("Сохранённые PDF", 3)
            st.caption(str(corpus.pdf_dir))

            def label(key):
                return f"{saved_files[key].name} · {key.removeprefix('upload-')[:8]}"

            if st.session_state.get(saved_key) not in saved_files:
                st.session_state.pop(saved_key, None)
            publication_id = st.selectbox("PDF из корпуса загрузок", list(saved_files), format_func=label, key=saved_key)
            path = corpus.pdf_dir / f"{publication_id}.pdf"
            if st.toggle("Предпросмотр сохранённого PDF", key=f"preview_saved_{domain}"):
                try:
                    with open_pdf(path) as document:
                        page = st.number_input("Страница сохранённого PDF", 1, document.page_count,
                                               key=f"saved_page_{publication_id}")
                        image, _ = render_page(document, page)
                    pdf_image(image, "235px", page)
                except (OSError, ValueError, RuntimeError):
                    st.error("Не удалось открыть сохранённый PDF.")
            try:
                if job and job.publication_id == publication_id:
                    if job.future.done():
                        outcome = job.future.result()
                else:
                    outcome = recorded_outcome(corpus, domain, publication_id)
            except (OSError, sqlite3.Error):
                st.warning("Не удалось прочитать статус из SQLite.")
        ready = outcome is not None and outcome.status == "ok" and not outcome.incomplete
        manual = outcome is not None and outcome.status == "needs_review"
        if publication_id and queue.engine is not None and not ready and not manual:
            st.caption("Извлечение отправляет данные публикации в KIE и может расходовать кредиты.")
            consent = st.checkbox("Разрешаю отправить данные этой публикации в KIE",
                                  key=f"upload_consent_{domain}_{publication_id}",
                                  disabled=running)
            label = "Повторить обработку" if outcome else "Обработать PDF"
            if st.button(label, type="primary", icon=":material/play_arrow:",
                         disabled=not consent or running, key="run_pdf_upload"):
                try:
                    queue.submit_saved(domain, publication_id)
                except ValueError as error:
                    st.warning(str(error))
                else:
                    st.rerun()
    with right, st.container(key="next_steps"):
        title("Статус обработки", 3)
        if running:
            st.fragment(wait_for_upload, run_every=2)(job)
        if publication_id and outcome:
            upload_status(domain, corpus, publication_id, outcome, open_corpus)
        elif publication_id and not running:
            st.info("PDF сохранён. Запусти обработку, чтобы получить записи.")
        elif not running:
            st.info("Сохрани PDF, чтобы запустить обработку.")
        if not running and corpus.db.is_file() and st.button("Открыть корпус загрузок", key="opened_uploads"):
            open_corpus(domain, corpus)


def select_pdf() -> tuple[str, bytes] | None:
    title("Файл публикации")
    revision = st.session_state.get("upload_revision", 0)
    upload = st.file_uploader("Перетащи PDF сюда или выбери файл на компьютере",
                              type=["pdf"], key=f"pdf_upload_{revision}")
    if upload is None:
        return None
    st.html('<span class="se-upload-selected" hidden></span>')
    name, data = Path(upload.name).name, upload.getvalue()
    publication_id = upload_id(data)
    if upload_preview(name, data, publication_id):
        return name, data
    return None


def upload_preview(name: str, data: bytes, publication_id: str) -> bool:
    key = "upload_page_" + publication_id
    try:
        with open_pdf(data) as document:
            title(Path(name).name, 3)
            st.caption(f"PDF · {len(data) / (1024 * 1024):.2f} МБ · страниц: {document.page_count}")
            title("Предпросмотр", 3)
            page = st.number_input("Страница предпросмотра", 1, document.page_count, key=key)
            image, _ = render_page(document, page)
    except (ValueError, RuntimeError) as error:
        st.error(str(error))
        valid = False
    else:
        pdf_image(image, "235px", page)
        valid = True
    if st.button("Убрать файл", icon=":material/delete:", key="upload_remove"):
        st.session_state.upload_revision = st.session_state.get("upload_revision", 0) + 1
        st.rerun()
    return valid


def wait_for_upload(job):
    if job.future.done():
        st.rerun()
    st.text(job.name)
    st.html("""
        <p>Обрабатываем PDF…</p>
        <div class="se-upload-progress" role="progressbar" aria-label="Обработка PDF"></div>
    """)
    st.caption("Можно перейти в другой раздел и вернуться сюда позже.")


def upload_status(domain, corpus, publication_id, outcome, open_corpus) -> None:
    if outcome.status == "ok" and not outcome.incomplete:
        if outcome.in_scope is False:
            st.info("Публикация исключена при отборе. Причина сохранена в карточке.")
        else:
            st.success("Обработка завершена. Данные сохранены в SQLite.")
            if outcome.review_count:
                st.warning(f"Записей для ручной сверки источника: {outcome.review_count}. Открой записи и сверь их с PDF.")
    elif outcome.status == "needs_review":
        st.warning("Для публикации требуется ручное решение об отборе.")
        if outcome.message:
            st.text(outcome.message)
        st.caption("Открой PDF для проверки. Решение передаётся через параметр CLI --reviews.")
    elif outcome.incomplete or outcome.status == "failed":
        stage = STAGE_LABELS.get(outcome.stage, "Обработка")
        st.error(f"Обработка не завершена. Этап — {stage}.")
        if outcome.failed_pass:
            st.text(f"Шаг конвейера — {outcome.failed_pass}")
        if reason := ERROR_LABELS.get(outcome.error_code):
            st.text(reason)
        elif outcome.message:
            st.text(outcome.message)
        if outcome.pending_count:
            st.caption(f"Необработанных блоков и ячеек: {outcome.pending_count}.")
        if outcome.stage == "parse":
            st.caption("При первом разборе проверь доступ к загрузке моделей Docling и RapidOCR.")
        st.caption("PDF сохранён. После устранения причины нажми «Повторить обработку».")
    elif outcome.status == "busy":
        st.info("Этот корпус обрабатывается в другом окне SciExtract. Повтори после завершения.")
    elif outcome.status == "local_failed":
        if outcome.error_code == "file_changed":
            st.error("Сохранённый PDF изменился. Сохрани исходный файл повторно.")
        else:
            st.error("Не удалось прочитать PDF или открыть SQLite. Проверь доступ к корпусу загрузок.")
    elif outcome.error_code == "missing_token":
        st.error("Сохрани ключ в разделе «Ключ API KIE» или настрой его в подключённом проекте, затем повтори обработку.")
    elif outcome.error_code == "missing_dependency":
        st.error("В подключённом Python не хватает зависимостей проекта.")
    elif outcome.error_code == "configuration":
        st.error("Проверь модель и настройки KIE в подключённом проекте.")
    else:
        st.error("Конвейер не запустился. Проверь полную установку проекта и настройки KIE.")
    if corpus.db.is_file() and (outcome.incomplete or outcome.status in {"ok", "needs_review", "failed"}):
        results = outcome.status == "ok" and not outcome.incomplete and outcome.in_scope is True
        label = "Открыть записи" if results else "Открыть публикацию"
        if st.button(label, type="primary", key="open_processed_pdf"):
            open_corpus(domain, corpus, publication_id, results=results)
