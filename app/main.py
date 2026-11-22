"""Streamlit entry point for SciExtract."""

from contextlib import ExitStack
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import streamlit as st

from app.data_access import Corpus, publication_labels
from app.demo import seed_demo
from app.ingest import upload_corpus, upload_root
from app.presentation import DOMAINS, MODE, stylesheet, title
from app.records import FILTER_PREFIX, clear_filters, results_view
from app.secondary import comparison_view, corpus_issues, export_panel, issues_view, upload_view
from core.store import Store


SCREENS = {
    "records": ("Записи", ":material/database:"),
    "issues": ("Замечания", ":material/chat_bubble_outline:"),
    "compare": ("Сопоставление", ":material/link:"),
    "upload": ("Загрузка PDF", ":material/upload:"),
}


def set_domain(domain):
    if domain != st.session_state.domain:
        st.session_state.domain = domain
        reset_workspace()


def reset_workspace():
    clear_filters()
    for key in list(st.session_state):
        if key.startswith(("issue_", "match_", "export_")):
            del st.session_state[key]
    for key in ("last_export", "result_jump", "publication_focus"):
        st.session_state.pop(key, None)
    st.session_state.show_export = False


def set_screen(screen):
    st.session_state.screen = screen


def toggle_export():
    st.session_state.show_export = not st.session_state.get("show_export", False)


def toggle_theme():
    st.session_state.light = not st.session_state.get("light", False)


def nav(domain, screen, issue_count, mode):
    with st.container(key="nav", gap="small"):
        st.html("""
        <div class="se-brand">
          <span class="se-logo" aria-hidden="true">◇</span>
          <div><strong>SciExtract</strong><small>ВИНИТИ РАН · ЮФУ</small></div>
        </div>
        """)
        for (value, label), column in zip(DOMAINS.items(), st.columns([1.45, 1], gap="small")):
            column.button(label, key="domain_" + value, type="primary" if value == domain else "secondary",
                          width="stretch", on_click=set_domain, args=(value,))
        for value, (label, icon) in SCREENS.items():
            if value == "issues" and issue_count:
                label = f"{label}  ·  {issue_count}"
            st.button(label, icon=icon, key="navlink_" + value,
                      type="primary" if value == screen else "secondary",
                      width="stretch", on_click=set_screen, args=(value,))
        with st.container(key="nav_footer", gap="small"):
            label = "Тема: светлая" if st.session_state.get("light") else "Тема: тёмная"
            st.button(label, icon=":material/light_mode:", on_click=toggle_theme,
                      width="stretch", key="theme")
            if mode:
                st.caption(mode)


def connect_form(domain, corpus):
    with st.container(key="connect_panel", gap="small"):
        title("Подключить корпус")
        key = f"connect_{domain}"
        with st.form(key):
            db_path = st.text_input("Файл SQLite", value=str(corpus.db) if corpus else "",
                                    placeholder=r"C:\Проект\data\viniti.sqlite")
            pdf_dir = st.text_input("Папка с PDF", value=str(corpus.pdf_dir) if corpus else "",
                                    placeholder=r"C:\Проект\data\packs\solar\dev")
            connect = st.form_submit_button("Подключить", type="primary")
        if connect:
            try:
                attached = Corpus.connect(db_path, pdf_dir)
                with Store(attached.db):
                    pass
            except (ValueError, OSError, sqlite3.Error) as error:
                st.error(f"Не удалось подключить корпус. {error}")
            else:
                st.session_state.corpora[domain] = attached
                st.session_state.show_connect = False
                reset_workspace()
                st.rerun()
        if corpus and st.button("Отмена", key="cancel_connect"):
            st.session_state.show_connect = False
            st.rerun()
        if st.button("Открыть демо", icon=":material/play_arrow:", key="open_demo"):
            start_demo()


def start_demo():
    corpora = st.session_state.get("demo_corpora")
    if corpora is None:
        folder = TemporaryDirectory(prefix="sciextract-demo-")
        try:
            corpora = seed_demo(Path(folder.name))
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            folder.cleanup()
            st.error(f"Не удалось открыть демо. {error}")
            return
        st.session_state.demo_directory = folder
        st.session_state.demo_corpora = corpora
    st.session_state.corpora.update(corpora)
    st.session_state.show_connect = False
    st.session_state.screen = "records"
    reset_workspace()
    st.rerun()


def connection_line(corpus):
    name, change = st.columns([2.5, 1], gap="small")
    name.caption(f"Корпус · {corpus.pdf_dir}")
    if change.button("Сменить корпус", key="change_corpus"):
        st.session_state.show_connect = True
        st.rerun()


def open_uploaded_corpus(domain, corpus, publication_id=None, *, results=False):
    st.session_state.corpora[domain] = corpus
    st.session_state.screen = "records"
    st.session_state.show_connect = False
    reset_workspace()
    st.session_state.record_scope = "Результаты" if results else "Публикации"
    if publication_id:
        if results:
            st.session_state[FILTER_PREFIX + "publication"] = publication_id
        else:
            st.session_state.publication_focus = publication_id
    st.rerun()


def render_workspace(domain, screen, corpus, store):
    if screen == "upload":
        title("Загрузка PDF", 1)
        st.caption("Добавь научную публикацию для извлечения данных.")
        upload_view(domain, open_uploaded_corpus)
        return
    heading, action = st.columns([2.5, 1], gap="small")
    with heading:
        title(SCREENS[screen][0], 1)
        domain_label = "Солнечные элементы" if domain == "solar" else DOMAINS[domain]
        st.caption(domain_label)
    if corpus is None or store is None or st.session_state.get("show_connect"):
        connect_form(domain, corpus)
        return
    if screen == "records":
        action.button("Выгрузить CSV", type="primary", key="export_toggle", on_click=toggle_export)
    connection_line(corpus)
    publications = store.list_publications(domain, corpus.pdf_dir)
    attempts = store.attempts(domain, corpus.pdf_dir)
    if not publications and not attempts:
        st.info("Для этой папки и домена в базе пока нет сохранённых попыток. "
                "Выбери папку, с которой запускалась обработка.")
    if screen == "records":
        if st.session_state.get("show_export"):
            export_panel(store, domain, corpus, publications, attempts)
        results_view(store, domain, corpus, publications, attempts)
    elif screen == "issues":
        issues_view(corpus_issues(store, domain, corpus, publications),
                    publication_labels(publications), corpus, domain)
    elif screen == "compare":
        comparison_view(store, domain, corpus, publications, attempts)


def main():
    st.set_page_config(page_title="SciExtract", page_icon="◇", layout="wide")
    st.html(stylesheet())
    if st.session_state.get("light"):
        st.html('<span id="sciextract-light" aria-hidden="true"></span>')
    domain = st.session_state.setdefault("domain", "solar")
    screen = st.session_state.setdefault("screen", "records")
    if "corpora" not in st.session_state:
        root = upload_root()
        st.session_state.corpora = {
            name: corpus for name in DOMAINS
            if (corpus := upload_corpus(root, name)).db.is_file() and corpus.pdf_dir.is_dir()
        }
    corpora = st.session_state.corpora
    corpus = corpora.get(domain)
    st.session_state.setdefault("result_offset", 0)
    st.session_state.setdefault("result_key", None)

    with ExitStack() as stack:
        store, count, mode, connection_error = None, 0, None, None
        if corpus and screen != "upload":
            try:
                if not corpus.db.is_file() or not corpus.pdf_dir.is_dir():
                    raise ValueError("Путь к SQLite или папке PDF больше недоступен.")
                candidate = stack.enter_context(Store(corpus.db))
                count = candidate.count_issues(domain, corpus.pdf_dir)
                modes = {item["mode"] for item in candidate.attempts(domain, corpus.pdf_dir).values()}
                if len(modes) == 1:
                    key = next(iter(modes))
                    mode = MODE.get(key, "Подготовленный корпус")
                elif modes:
                    mode = "Корпус со смешанными режимами"
                store = candidate
            except (ValueError, OSError, sqlite3.Error) as error:
                connection_error = str(error)
        with st.container(key="shell"):
            navigation, content = st.columns([226, 948], gap="small")
            with navigation:
                nav(domain, screen, count, mode)
            with content, st.container(key="workspace"):
                if connection_error:
                    st.warning(connection_error)
                render_workspace(domain, screen, corpus, store)


if __name__ == "__main__":
    main()
