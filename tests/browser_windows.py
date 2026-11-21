"""Exercise SciExtract.exe with Chromium and synthetic data only."""

from base64 import b64decode
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image
from playwright.sync_api import Locator, Page, expect, sync_playwright
import pymupdf

from core.submission import HEADERS
from launch_sciextract import HOST, free_port, stop_server, wait_until_ready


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
    page.get_by_role("button", name=re.compile("Открыть демо")).click()
    search = page.get_by_placeholder("Поиск по публикации или показателю")
    search.fill("вымышленный показатель")
    search.press("Enter")
    expect(page.get_by_text("По этим условиям результатов нет.", exact=True)).to_be_visible()
    search.fill("Voc")
    search.press("Enter")
    select_first_row(page)
    expect(page.get_by_text("D001 · S3", exact=True)).to_be_visible()
    check_highlight(page)

    page.locator(".st-key-navlink_issues button").click()
    expect(page.get_by_role("heading", name="Замечания", exact=True)).to_be_visible()
    select_first_row(page)
    expect(page.get_by_text("Для проверки PCE в примере не заданы Jsc и FF.", exact=True)).to_be_visible()
    page.get_by_role("button", name="Открыть запись S1").click()
    expect(page.get_by_text("D001 · S1", exact=True)).to_be_visible()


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


def check_pdf_upload(page: Page) -> None:
    page.locator(".st-key-navlink_upload button").click()
    with pymupdf.open() as pdf:
        for index in range(1, 3):
            pdf.new_page().insert_text((45, 60), f"Synthetic page {index}")
        contents = pdf.tobytes()
    uploader = page.locator('input[type="file"]')
    uploader.set_input_files({"name": "browser-fixture.pdf", "mimeType": "application/pdf", "buffer": contents})
    expect(page.get_by_role("heading", name="browser-fixture.pdf")).to_be_visible()
    expect(page.get_by_role("img", name="Страница 1 PDF")).to_be_visible()
    page_number = page.locator('[class*="st-key-upload_page_upload-"] input')
    page_number.fill("2")
    page_number.press("Enter")
    expect(page.get_by_role("img", name="Страница 2 PDF")).to_be_visible()
    page.get_by_role("button", name="Сохранить PDF").click()
    expect(page.get_by_text("PDF сохранён в корпусе загрузок.")).to_be_visible()
    page.get_by_role("button", name=re.compile("Убрать файл")).click()
    expect(page.get_by_role("heading", name="browser-fixture.pdf")).to_have_count(0)
    page.reload()
    page.locator(".st-key-navlink_upload button").click()
    saved_pdf = page.get_by_role("combobox", name="PDF из корпуса загрузок")
    select_option(page, saved_pdf, r"^browser-fixture\.pdf · ")
    page.get_by_text("Разрешаю отправить данные этой публикации в KIE", exact=True).click()
    page.get_by_role("button", name="Обработать PDF").click()
    expect(page.get_by_text("Обработка завершена. Данные сохранены в SQLite.")).to_be_visible(timeout=20000)
    page.get_by_role("button", name="Открыть записи").click()
    expect(page.get_by_test_id("stDataFrame")).to_be_visible()


def save_upload_case(page: Page, name: str, suffix: bytes) -> None:
    page.locator(".st-key-navlink_upload button").click()
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((45, 60), "Synthetic publication")
        contents = pdf.tobytes() + b"\n% " + suffix
    page.locator('input[type="file"]').set_input_files({
        "name": name, "mimeType": "application/pdf", "buffer": contents,
    })
    page.get_by_role("button", name="Сохранить PDF").click()
    expect(page.get_by_text("PDF сохранён в корпусе загрузок.")).to_be_visible()
    page.get_by_text("Разрешаю отправить данные этой публикации в KIE", exact=True).click()
    page.get_by_role("button", name="Обработать PDF").click()


def check_part_retry(page: Page) -> None:
    save_upload_case(page, "retry.pdf", b"part fails once")
    expect(page.get_by_text(re.compile("Этап:.*Результаты.*часть 2"))).to_be_visible(timeout=25000)
    expect(page.get_by_text(re.compile("KIE требует оплату"))).to_be_visible()
    expect(page.get_by_role("button", name="Скачать сохранённый PDF")).to_be_enabled()
    page.get_by_role("button", name="Открыть публикацию").click()
    page.get_by_role("button", name="Выгрузить CSV").click()
    expect(page.get_by_role("button", name="Сформировать ZIP")).to_be_disabled()
    page.locator(".st-key-navlink_upload button").click()
    retry = page.get_by_role("button", name="Повторить обработку")
    expect(retry).to_be_visible()
    consent = "Разрешаю отправить данные этой публикации в KIE"
    if not page.get_by_role("checkbox", name=consent).is_checked():
        page.get_by_text(consent, exact=True).click()
    page.get_by_role("button", name="Повторить обработку").click()
    expect(page.get_by_text("Обработка завершена. Данные сохранены в SQLite.")).to_be_visible(timeout=25000)
    page.get_by_role("button", name="Открыть записи").click()
    page.get_by_role("button", name="Выгрузить CSV").click()
    expect(page.get_by_role("button", name="Сформировать ZIP")).to_be_enabled()


def check_disputed_source(page: Page) -> None:
    domain = page.locator(".st-key-domain_rag button")
    domain.click()
    expect(domain).to_have_attribute("kind", "primary")
    save_upload_case(page, "disputed.pdf", b"disputed source")
    expect(page.get_by_text(re.compile("Есть записи со спорным источником"))).to_be_visible(timeout=25000)
    page.get_by_role("button", name="Открыть записи").click()
    expect(page.get_by_text("Корпус · ", exact=False)).to_contain_text(r"\rag\pdf")
    expect(page.get_by_test_id("stDataFrame")).to_be_visible()
    page.get_by_role("button", name="Выгрузить CSV").click()
    page.get_by_role("button", name="Сформировать ZIP").click()
    expect(page.get_by_text(re.compile("Записей со спорным источником вне CSV: 1"))).to_be_visible()
    expect(page.get_by_role("button", name="Скачать ZIP")).to_be_enabled()


def fixture_engine(directory: Path) -> Path:
    folder = directory / "test engine"
    folder.mkdir()
    project = Path(__file__).resolve().parents[1]
    (folder / "cli.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(project)!r})\n"
        "from cli import main\n"
        "args = sys.argv[1:]\n"
        "idx = args.index('--provider')\n"
        "args[idx:idx + 2] = ['--adapter', 'tests.test_ui_ingest:fixture_stages']\n"
        "raise SystemExit(main(args))\n",
        encoding="utf-8",
    )
    return folder


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    executable = Path(sys.argv[1]).resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    output = Path("build/browser-check")
    output.mkdir(parents=True, exist_ok=True)
    port = free_port()
    url = f"http://{HOST}:{port}"
    with TemporaryDirectory(prefix="sciextract-browser-") as directory, (output / "server.log").open("wb") as log:
        data = Path(directory)
        engine = fixture_engine(data)
        server = subprocess.Popen([str(executable), "--serve", str(port), "--engine-project", str(engine),
                                   "--engine-python", sys.executable, "--uploads-dir", str(data / "uploads")],
                                  cwd=executable.parent,
                                  stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until_ready(server, port)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
                context.route("**/*", lambda route: (
                    route.continue_() if route.request.url.startswith(url + "/") else route.abort()
                ))
                context.tracing.start(screenshots=True, snapshots=True)
                failures = []
                try:
                    for check in (check_solar, check_rag, check_pdf_upload, check_part_retry, check_disputed_source):
                        page = context.new_page()
                        try:
                            page.goto(url)
                            expect(page).to_have_title("SciExtract")
                            check(page)
                            expect(page.get_by_test_id("stException")).to_have_count(0)
                            print(f"{check.__name__}: OK", flush=True)
                        except Exception as error:
                            error.add_note(check.__name__)
                            failures.append(error)
                            print(page.locator("main").inner_text(timeout=2000)[:4500], flush=True)
                            page.screenshot(path=output / f"{check.__name__}.png", full_page=True)
                        finally:
                            page.close()
                    if failures:
                        context.tracing.stop(path=output / "trace.zip")
                        raise ExceptionGroup("SciExtract browser checks failed", failures)
                finally:
                    browser.close()
        finally:
            stop_server(server)


if __name__ == "__main__":
    main()
