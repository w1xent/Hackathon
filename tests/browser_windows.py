"""Exercise SciExtract.exe with Chromium and synthetic data only."""

from base64 import b64decode
from csv import DictReader
from hashlib import file_digest, sha256
from io import BytesIO
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

from PIL import Image
from playwright.sync_api import Locator, Page, expect, sync_playwright

from core.submission import HEADERS
from launch_sciextract import is_ready, stop_server
from tests.windows_fixtures import mock_kie, synthetic_paper


def select_first_row(page: Page) -> None:
    # Glide draws the checkboxes on canvas and handles pointer input on its scroll layer.
    scroller = page.get_by_test_id("stDataFrame").locator(".dvn-scroller")
    scroller.click(position={"x": 17, "y": 56})


def select_option(page: Page, control: Locator, value: str) -> None:
    control.click()
    page.get_by_role("option", name=re.compile(value)).click()


def check_highlight(page: Page) -> None:
    page.get_by_role("button", name=re.compile("Открыть PDF")).click()
    pdf = page.get_by_role("img", name="Страница 1 PDF")
    expect(pdf).to_be_visible()
    expect(page.get_by_text("цитата · оранжевый", exact=False)).to_be_visible()
    expect(page.get_by_text("число · розовый", exact=False)).to_be_visible()
    source = pdf.get_attribute("src")
    if not source or not source.startswith("data:image/png;base64,"):
        raise AssertionError("The PDF preview has no embedded PNG")
    png = b64decode(source.split(",", 1)[1])
    with Image.open(BytesIO(png)) as image:
        colors = image.convert("RGB").getcolors(100000)
    if not colors or not any(red > green + 25 and green > blue + 20 for _, (red, green, blue) in colors):
        raise AssertionError("No colored citation highlight was drawn on the PDF")
    page.get_by_role("button", name=re.compile("К записи")).click()
    expect(page.get_by_text("D001 · S3", exact=True)).to_be_visible()


def check_solar(page: Page) -> None:
    expect(page.get_by_role("button", name="SOLAR", exact=True)).to_be_visible()
    page.get_by_role("button", name=re.compile("Открыть демо")).click()
    search = page.get_by_placeholder("Поиск по публикации или показателю")
    search.fill("вымышленный показатель")
    search.press("Enter")
    expect(page.get_by_text("По этим условиям результатов нет.", exact=True)).to_be_visible()
    search.fill("Voc")
    search.press("Enter")
    expect(page.get_by_text("D001 · S3", exact=True)).to_be_visible()
    check_highlight(page)

    page.locator(".st-key-navlink_issues button").click()
    expect(page.get_by_role("heading", name="Замечания", exact=True)).to_be_visible()
    select_first_row(page)
    expect(page.get_by_text("Для проверки PCE в примере не заданы Jsc и FF.", exact=True)).to_be_visible()
    page.get_by_role("button", name="Открыть запись S1").click()
    expect(page.get_by_text("D001 · S1", exact=True)).to_be_visible()


def check_theme_contrast(page: Page) -> None:
    def select_theme(name: str) -> None:
        page.get_by_test_id("stMainMenuButton").click()
        option = page.get_by_role("menuitemradio", name=re.compile(rf"\b{name}\b", re.IGNORECASE))
        option.click()
        expect(page.get_by_test_id("stApp")).to_have_css("color-scheme", name.lower())
        if option.is_visible():
            page.keyboard.press("Escape")
            expect(option).to_be_hidden()

    def median_table_brightness() -> int:
        canvas = page.get_by_test_id("stDataFrame").locator("canvas").first
        with Image.open(BytesIO(canvas.screenshot())) as image:
            histogram = image.convert("L").histogram()
        midpoint = sum(histogram) / 2
        cumulative = 0
        for lightness, pixels in enumerate(histogram):
            cumulative += pixels
            if cumulative > midpoint:
                return lightness
        raise AssertionError("The data table canvas is empty")

    select_theme("Light")
    expect(page.get_by_role("heading", name="Подключить корпус")).to_have_css("color", "rgb(39, 28, 38)")
    expect(page.get_by_placeholder(r"C:\Проект\data\viniti.sqlite")).to_have_css("color", "rgb(39, 28, 38)")
    active_label = page.locator(".st-key-navlink_records button p")
    expect(active_label).to_have_css("color", "rgb(39, 28, 38)")
    page.get_by_role("button", name=re.compile("Открыть демо")).click()
    assert median_table_brightness() > 180, "The data table kept its dark palette in the light theme"
    select_theme("Dark")
    expect(active_label).to_have_css("color", "rgb(255, 255, 255)")
    assert median_table_brightness() < 100, "The data table did not return to the dark palette"
    select_theme("Light")
    page.locator(".st-key-navlink_upload button").click()
    dropzone = page.get_by_test_id("stFileUploaderDropzone")
    expect(dropzone).to_have_css("background-color", "rgb(250, 244, 248)")
    expect(dropzone).to_have_css("color", "rgb(39, 28, 38)")
    select_theme("Dark")


def check_rag(page: Page) -> None:
    page.get_by_role("button", name=re.compile("Открыть демо")).click()
    expect(page.get_by_test_id("stDataFrame")).to_be_visible()
    page.get_by_role("button", name="RAG", exact=True).click()
    expect(page.locator(".st-key-workspace").get_by_text("RAG", exact=True)).to_be_visible()
    page.locator(".st-key-navlink_compare button").click()
    expect(page.get_by_role("heading", name="Сопоставление", exact=True)).to_be_visible()
    expect(page.get_by_test_id("stException")).to_have_count(0)
    left = page.locator(".st-key-match_left").get_by_role("combobox")
    right = page.locator(".st-key-match_right").get_by_role("combobox")
    select_option(page, left.nth(0), r"D001")
    select_option(page, left.nth(1), r"^R1 ·")
    select_option(page, right.nth(0), r"D001")
    select_option(page, right.nth(1), r"^R2 ·")
    expect(page.get_by_text("Результаты сопоставимы.", exact=True)).to_be_visible()
    select_option(page, right.nth(1), r"^R3 ·")
    expect(page.get_by_text("Результаты несопоставимы.", exact=True)).to_be_visible()
    expect(page.get_by_text("Условия различаются", exact=True)).to_be_visible()

    page.locator(".st-key-navlink_records button").click()
    page.get_by_role("button", name="Выгрузить CSV").click()
    page.get_by_role("button", name="Сформировать ZIP").click()
    with page.expect_download() as pending:
        page.get_by_role("button", name="Скачать ZIP").click()
    download = pending.value
    if download.suggested_filename != "sciextract-rag.zip":
        raise AssertionError("The archive name does not identify the active domain")
    with ZipFile(download.path()) as archive:
        if set(archive.namelist()) != {f"{table}.csv" for table in HEADERS["rag"]}:
            raise AssertionError("The ZIP does not contain the seven RAG CSV files")
        if "Recall" not in archive.read("results.csv").decode("utf-8-sig"):
            raise AssertionError("RAG results are missing from the downloaded archive")


def open_uploads(page):
    page.locator(".st-key-navlink_upload button").click()


def upload_fixture(page: Page, name: str) -> str:
    contents = synthetic_paper(name)
    page.locator('input[type="file"]').set_input_files(
        {"name": name, "mimeType": "application/pdf", "buffer": contents}
    )
    expect(page.get_by_role("heading", name=name)).to_be_visible()
    page.get_by_role("button", name="Сохранить PDF").click()
    expect(page.get_by_text("PDF сохранён в корпусе загрузок.")).to_be_visible()
    return f"upload-{sha256(contents).hexdigest()}"


def submit_pdf(page, label):
    label_text = "Разрешаю отправить данные этой публикации в KIE"
    if not page.get_by_role("checkbox", name=label_text).is_checked():
        page.get_by_text(label_text, exact=True).click()
    page.get_by_role("button", name=label, exact=True).click()


def successful_upload(page):
    expect(page.get_by_text("Обработка завершена. Данные сохранены в SQLite.")).to_be_visible(timeout=300000)
    expect(page.get_by_role("progressbar", name="Обработка PDF")).to_have_count(0)
    page.get_by_role("button", name="Открыть записи", exact=True).click()
    expect(page.get_by_role("button", name="Открыть PDF")).to_be_visible(timeout=20000)


def check_csv(page, publication_id):
    page.get_by_role("button", name="Выгрузить CSV", exact=True).click()
    page.get_by_role("button", name="Сформировать ZIP").click()
    with page.expect_download() as saved:
        page.get_by_role("button", name="Скачать ZIP").click()
    with ZipFile(saved.value.path()) as archive:
        assert set(archive.namelist()) == {f"{table}.csv" for table in HEADERS["solar"]}
        rows = list(DictReader(archive.read("results.csv").decode("utf-8").splitlines()))
        row, = rows
        assert row["publication_id"] == publication_id and row["raw_value"] == "22.4", row
        assert row["source_page"] == "1" and "22.4" in row["source_fragment"], row


def set_key(page, key):
    settings = page.get_by_text("Ключ API KIE", exact=True)
    if not page.get_by_label("Ключ KIE", exact=True).is_visible():
        settings.click()
    page.get_by_label("Ключ KIE", exact=True).fill(key)
    page.get_by_role("button", name="Сохранить ключ KIE").click()
    expect(page.get_by_text("Ключ KIE сохранён на этом компьютере.")).to_be_visible()


def check_portable_upload(page, mock, user_dir):
    open_uploads(page)
    tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").is_file() or Path(
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe").is_file()
    if not tesseract:
        expect(page.get_by_text("Tesseract не найден.", exact=False)).to_be_visible()
    pid = upload_fixture(page, "fresh paper.pdf")
    expect(page.get_by_role("img", name="Страница 1 PDF")).to_be_visible()
    expect(page.get_by_role("button", name=re.compile("Убрать файл"))).to_be_visible()
    page.get_by_role("button", name=re.compile("Убрать файл")).click()
    page.reload()
    open_uploads(page)
    saved = page.get_by_role("combobox", name="PDF из корпуса загрузок")
    expect(saved).to_have_value(re.compile(r"^fresh paper\.pdf · "))

    submit_pdf(page, "Обработать PDF")
    expect(page.get_by_text("Сохрани ключ в разделе", exact=False)).to_be_visible(timeout=45000)
    set_key(page, "invalid-test-key")
    submit_pdf(page, "Повторить обработку")
    expect(page.get_by_text("KIE отклонил ключ или доступ.", exact=False)).to_be_visible(timeout=300000)
    print("New PDF: missing and rejected API keys diagnosed by the packaged CLI", flush=True)
    set_key(page, "synthetic-test-key")
    assert 'KIE_API_KEY="synthetic-test-key"' in (user_dir / "SciExtract" / ".env").read_text(encoding="utf-8")
    submit_pdf(page, "Повторить обработку")
    expect(page.get_by_role("progressbar", name="Обработка PDF")).to_be_visible(timeout=15000)
    successful_upload(page)
    expect(page.get_by_text("Источник подтверждён", exact=True)).to_be_visible()
    expect(page.get_by_text("22.4%", exact=False).first).to_be_visible()
    page.get_by_role("button", name="Открыть PDF").click()
    expect(page.get_by_role("img", name="Страница 1 PDF")).to_be_visible()
    page.get_by_role("button", name=re.compile("К записи")).click()
    check_csv(page, pid)
    print("New PDF: saved after reload, bundled CLI ran, verified source opened, seven CSVs checked", flush=True)

    open_uploads(page)
    mock.fail_results = True
    interrupted = upload_fixture(page, "retry paper.pdf")
    submit_pdf(page, "Обработать PDF")
    expect(page.get_by_text("KIE требует оплату.", exact=False)).to_be_visible(timeout=300000)
    expect(page.get_by_text("Шаг конвейера — results", exact=True)).to_be_visible()
    page.get_by_text("Предпросмотр сохранённого PDF", exact=True).click()
    expect(page.get_by_role("img", name="Страница 1 PDF").last).to_be_visible()
    export_page = page.context.new_page()
    try:
        export_page.goto(page.url)
        export_page.get_by_role("button", name="Выгрузить CSV", exact=True).click()
        expect(export_page.get_by_role("button", name="Сформировать ZIP")).to_be_disabled()
        expect(export_page.get_by_role("button", name="Скачать ZIP")).to_have_count(0)
    finally:
        export_page.close()
    selected = page.get_by_role("combobox", name="PDF из корпуса загрузок")
    expect(selected).to_have_value(re.compile(r"^retry paper\.pdf · "))
    mock.fail_results = False
    before_retry = len(mock.calls)
    submit_pdf(page, "Повторить обработку")
    successful_upload(page)
    assert mock.calls[before_retry:] == [(interrupted, "results")], mock.calls[before_retry:]
    print("Incomplete PDF: billing and stage shown, PDF accessible, export blocked, retry reused cached passes",
          flush=True)

    open_uploads(page)
    mock.dispute = True
    upload_fixture(page, "disputed paper.pdf")
    submit_pdf(page, "Обработать PDF")
    expect(page.get_by_text("Записей для ручной сверки источника: 1.", exact=False)).to_be_visible(timeout=300000)
    successful_upload(page)
    expect(page.get_by_text("Нужна ручная сверка", exact=True)).to_be_visible()
    page.get_by_role("button", name="Открыть PDF").click()
    expect(page.get_by_role("img", name="Страница 1 PDF")).to_be_visible()
    page.get_by_role("button", name=re.compile("К записи")).click()
    page.get_by_role("button", name="Выгрузить CSV", exact=True).click()
    expect(page.get_by_role("button", name="Сформировать ZIP")).to_be_enabled()
    print("Disputed source: run completed, record and PDF visible, final export available", flush=True)


def launcher_url(process, log):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            details = log.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"SciExtract exited at launch with code {process.returncode}\n{details}")
        if match := re.search(r"SciExtract: http://127\.0\.0\.1:(\d+)", log.read_text(encoding="utf-8",
                                                                                     errors="replace")):
            if is_ready(int(match[1])):
                return f"http://127.0.0.1:{match[1]}"
        time.sleep(0.2)
    details = log.read_text(encoding="utf-8", errors="replace")
    raise RuntimeError(f"No SciExtract URL in the startup log\n{details}")


def portable_environment(profile, mock, certificate):
    env = {key.upper(): value for key, value in os.environ.items()
           if not key.upper().startswith(("KIE_", "SCIEXTRACT_", "PYTHON", "HF_", "DOCLING_"))
           and key.upper() not in {"TESSERACT_CMD", "TESSDATA_PREFIX", "VINITI_ENV_FILE"}}
    windir = Path(env["SYSTEMROOT"])
    env["PATH"] = os.pathsep.join(map(str, (windir / "System32", windir)))
    assert shutil.which("python.exe", path=env["PATH"]) is None
    env.update(LOCALAPPDATA=str(profile), HF_HUB_OFFLINE="1", KIE_BASE_URL=mock.url,
               KIE_STRUCTURED_OUTPUTS="json_schema", SSL_CERT_FILE=str(certificate), NO_PROXY="127.0.0.1")
    return env


def verify_browser(executable, directory, output):
    log_path = output / "portable-server.log"
    profile = directory / "Чистый профиль"
    profile.mkdir()
    with mock_kie(directory) as (mock, certificate), log_path.open("wb") as log:
        env = portable_environment(profile, mock, certificate)
        engine = executable.parent / "engine"
        python = engine / "python.exe"
        check_env = {**env, "DOCLING_ARTIFACTS_PATH": str(engine / "models"),
                     "HF_HOME": str(profile / "ocr-hf-cache")}
        checker = Path(__file__).with_name("check_windows_ocr.py").resolve()
        with (output / "ocr.log").open("wb") as check_log:
            ocr = subprocess.run([python, "-I", "-X", "utf8", checker], cwd=profile, env=check_env,
                                 stdout=check_log, stderr=subprocess.STDOUT, timeout=300)
        print((output / "ocr.log").read_text(encoding="utf-8", errors="replace").strip(), flush=True)
        print("Launch: no arguments, no Python on PATH, fresh profile, relocated ZIP, offline model files", flush=True)

        server = subprocess.Popen([str(executable)], cwd=profile, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            url = launcher_url(server, log_path)
            with sync_playwright() as playwright, playwright.chromium.launch() as browser:
                context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
                context.route("**/*", lambda route: (
                    route.continue_() if route.request.url.startswith(url + "/") else route.abort()
                ))
                context.tracing.start(screenshots=True, snapshots=True)
                failures = []
                try:
                    for name, check in (
                        ("solar_demo", check_solar), ("rag_demo", check_rag),
                        ("theme_contrast", check_theme_contrast),
                        ("portable_upload", lambda page: check_portable_upload(page, mock, profile)),
                    ):
                        page = context.new_page()
                        page.on("pageerror", lambda error: print(f"Browser error: {error}", flush=True))
                        try:
                            page.goto(url)
                            expect(page).to_have_title("SciExtract")
                            check(page)
                            expect(page.get_by_test_id("stException")).to_have_count(0)
                            print(f"{name}: OK", flush=True)
                        except Exception as error:
                            error.add_note(name)
                            failures.append(error)
                            print(page.locator("main").inner_text(timeout=2000)[:4500], flush=True)
                            page.screenshot(path=output / f"{name}-failed.png", full_page=True)
                        finally:
                            page.close()
                    if failures:
                        context.tracing.stop(path=output / "trace.zip")
                        raise ExceptionGroup("SciExtract browser checks failed", failures)
                finally:
                    context.close()
        finally:
            if server.poll() is None:
                subprocess.run([str(Path(env["SYSTEMROOT"]) / "System32" / "taskkill.exe"),
                                "/PID", str(server.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, check=False)
            stop_server(server)
        ocr.check_returncode()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    archive = Path(sys.argv[1]).resolve()
    with archive.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    assert archive.with_suffix(".zip.sha256").read_text(encoding="ascii").split()[0] == digest
    print(f"SHA-256 {digest}  {archive.name}", flush=True)
    output = Path("build/browser-check").resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="sciextract-") as workspace:
        directory = Path(workspace)
        package = directory / "Новая папка"
        with ZipFile(archive) as zipped:
            required = {"SciExtract.exe", "engine/python.exe", "engine/.env.example",
                        "engine/Lib/site-packages/cli.py"}
            assert required.issubset(zipped.namelist()), sorted(required - set(zipped.namelist()))
            zipped.extractall(package)
        verify_browser(package / "SciExtract.exe", directory, output)


if __name__ == "__main__":
    main()
