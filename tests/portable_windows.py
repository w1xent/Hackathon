"""Exercise the released ZIP using its own engine and real PDF parsing.

Only KIE's responses are replaced, by an HTTPS service on loopback.
"""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from zipfile import ZipFile

import certifi
from playwright.sync_api import expect, sync_playwright
import pymupdf
import trustme

from core.submission import HEADERS
from launch_sciextract import HOST, free_port, stop_server, wait_until_ready
from tests.browser_windows import select_first_row


TITLE = "Thin-film perovskite solar cells"
RESULT = "Mean PCE reached 21.1%."


def sample_pdf() -> bytes:
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((42, 58), TITLE, fontsize=20)
        page.insert_text((42, 100), "Abstract", fontsize=14)
        page.insert_text((42, 127), "We report single-junction solar cells based on perovskite thin films.")
        page.insert_text((42, 170), "Experimental methods", fontsize=14)
        page.insert_text((42, 195), "We fabricated planar n-i-p devices on FTO.")
        page.insert_text((42, 217), "Current density J-V scans were measured in reverse.")
        page.insert_text((42, 260), "Results", fontsize=14)
        page.insert_text((42, 285), RESULT)
        return doc.tobytes()


@contextmanager
def fixture_kie(root):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/responses"
            assert self.headers["Authorization"] == "Bearer portable-window-fixture"
            stage = body["text"]["format"]["schema"]["title"].removeprefix("Pass_")
            request = json.loads(body["input"][-1]["content"][0]["text"])
            seen.append(stage)
            entities = {"publication_materials": {"Publication": [], "Material": []},
                        "devices_layers": {"Device": [], "Layer": []},
                        "measurements": {"Measurement": []}, "results": {"Result": []}}[stage]
            for needle, key in ((TITLE, "Publication"), (RESULT, "Result")):
                if key not in entities:
                    continue
                block = next(item for item in request["blocks"]
                             if needle in (item.get("text_pdf") or item.get("text") or ""))
                record = {"provenance": {"source_block_ids": [block["block_id"]],
                                         "source_fragment": needle, "source_page": 1}}
                fields = ({"title": TITLE} if key == "Publication" else
                          {"result_id": "R1", "metric_name": "PCE", "raw_value": "21.1",
                           "raw_unit": "%", "aggregation": "mean", "result_origin": "primary"})
                entities[key].append({**fields, **record})
            response = {"status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(entities)}]},
            ]}
            encoded = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    ca = trustme.CA()
    ca_path = root / "fixture-ca.pem"
    ca.cert_pem.write_to_path(ca_path)
    # The fixture CA joins the public roots so Docling and OCR can download models.
    ca_path.write_bytes(Path(certifi.where()).read_bytes() + b"\n" + ca_path.read_bytes())
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ca.issue_cert(HOST).configure_cert(context)
    with ThreadingHTTPServer((HOST, 0), Handler) as fixture:
        fixture.socket = context.wrap_socket(fixture.socket, server_side=True)
        worker = Thread(target=fixture.serve_forever, daemon=True)
        worker.start()
        try:
            yield fixture.server_port, ca_path, seen
        finally:
            fixture.shutdown()
            worker.join()


def browser_walkthrough(page, url):
    page.goto(url)
    page.locator(".st-key-navlink_upload button").click()
    page.locator("input[type=file]").set_input_files({
        "name": "new-publication.pdf", "mimeType": "application/pdf", "buffer": sample_pdf(),
    })
    expect(page.get_by_role("img", name="Страница 1 PDF")).to_be_visible()
    page.get_by_role("button", name="Сохранить PDF").click()
    expect(page.get_by_text("PDF сохранён в корпусе загрузок.")).to_be_visible()
    print("PASS new PDF preview and save", flush=True)
    page.get_by_label("Ключ KIE", exact=True).fill("portable-window-fixture")
    page.get_by_role("button", name="Сохранить ключ").click()
    expect(page.get_by_text("Ключ KIE сохранён.")).to_be_visible()
    page.get_by_text("Разрешаю отправить данные этой публикации в KIE", exact=True).click()
    page.get_by_role("button", name="Обработать PDF").click()
    success = page.get_by_text("Обработка завершена. Данные сохранены в SQLite.", exact=True)
    other = page.locator(".st-key-next_steps [data-testid=stAlert]").filter(has_text=re.compile(
        "Обработка не завершена|Конвейер не запустился|ручное решение|исключена при отборе|Сохрани ключ KIE",
    ))
    expect(success.or_(other).first).to_be_visible(timeout=480_000)
    expect(success).to_be_visible(timeout=3000)
    print("PASS embedded Python, CLI, Docling and KIE protocol", flush=True)
    page.get_by_role("button", name="Открыть записи").click()
    expect(page.get_by_test_id("stDataFrame")).to_be_visible()
    select_first_row(page)
    page.get_by_role("button", name="Открыть PDF").click()
    expect(page.get_by_role("img", name="Страница 1 PDF")).to_be_visible()
    expect(page.get_by_text("цитата · оранжевый", exact=False)).to_be_visible()
    page.get_by_role("button", name="К записи").click()
    print("PASS open extracted record and highlighted PDF evidence", flush=True)
    page.get_by_role("button", name="Выгрузить CSV").click()
    page.get_by_role("button", name="Сформировать ZIP").click()
    with page.expect_download() as pending:
        page.get_by_role("button", name="Скачать ZIP").click()
    with ZipFile(pending.value.path()) as exported:
        assert set(exported.namelist()) == {f"{table}.csv" for table in HEADERS["solar"]}
        assert "21.1" in exported.read("results.csv").decode("utf-8-sig")
    print("PASS exported seven CSV files with the new result", flush=True)


def scan_pdf(root):
    raster = root / "raster.pdf"
    with pymupdf.open(stream=sample_pdf(), filetype="pdf") as original, pymupdf.open() as scan:
        page = scan.new_page()
        page.insert_image(page.rect, pixmap=original[0].get_pixmap(dpi=200))
        scan.save(raster)
    return raster


def scan_check(extracted, env, raster):
    engine = extracted / "engine"
    code = (
        "from pathlib import Path; from core.parse import parse_pdf; from core import tesseract; "
        "import sys; p=Path(sys.argv[1]); "
        "out=parse_pdf(p, domain='rag', set_name='portable', ocr='on'); "
        "assert out['status']=='success', out.get('status'); "
        "assert 'perovskite' in ' '.join(w['text'] for w in out['ocr_pages']['1']['words']).lower(); "
        "print('PASS actual RapidOCR result on raster PDF'); "
        "print('Tesseract:', tesseract.version() or 'not installed (independent citation check unavailable)'); "
    )
    subprocess.run([str(engine / "python/python.exe"), "-X", "utf8", "-c", code, str(raster)],
                   cwd=engine / "project", env=env, check=True, timeout=480)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    archive = Path(sys.argv[1]).resolve(strict=True)
    output = Path("build/portable-check")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="SciExtract Portable ") as directory:
        root = Path(directory)
        extracted = root / "Extracted application"
        with ZipFile(archive) as bundle:
            bundle.extractall(extracted)
        executable = extracted / "SciExtract.exe"
        assert executable.is_file()
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("PYTHON", "SCIEXTRACT_", "KIE_", "HF_"))}
        env.update(PATH=str(Path(env["SYSTEMROOT"]) / "System32"), LOCALAPPDATA=str(root / "AppData"),
                   HF_HOME=str(root / "fresh-model-cache"), HF_HUB_DISABLE_SYMLINKS_WARNING="1",
                   OMP_NUM_THREADS="2")
        assert shutil.which("python", path=env["PATH"]) is None
        assert not Path(env["HF_HOME"]).exists()
        raster = scan_pdf(root)
        print("PASS relocated ZIP, isolated AppData and PATH without Python, empty model cache", flush=True)
        with (output / "launcher.log").open("wb") as launcher_log:
            subprocess.run([str(executable), "--check"], env=env, cwd=root, stdout=launcher_log,
                           stderr=subprocess.STDOUT, check=True, timeout=120)
        print("PASS launcher startup from extracted ZIP without external Python", flush=True)
        with fixture_kie(root) as (fixture_port, ca, seen), sync_playwright() as playwright:
            env.update(KIE_BASE_URL=f"https://{HOST}:{fixture_port}/v1", KIE_STRUCTURED_OUTPUTS="json_schema",
                       KIE_MODEL="deepseek-v4-1-flash", SSL_CERT_FILE=str(ca))
            port = free_port()
            with (output / "server.log").open("wb") as log:
                server = subprocess.Popen([str(executable), "--serve", str(port)], cwd=root, env=env,
                                          stdout=log, stderr=subprocess.STDOUT)
                try:
                    wait_until_ready(server, port)
                    browser = playwright.chromium.launch()
                    try:
                        page = browser.new_page(viewport={"width": 1440, "height": 900})
                        try:
                            browser_walkthrough(page, f"http://{HOST}:{port}")
                            page.locator(".st-key-navlink_upload button").click()
                            page.locator("input[type=file]").set_input_files(str(raster))
                            expect(page.get_by_role("img", name="Страница 1 PDF")).to_be_visible()
                            python = extracted / "engine/python/python.exe"
                            found = subprocess.check_output(
                                [str(python), "-c", "from core.tesseract import available; print(available())"],
                                env=env, text=True, timeout=30,
                            ).strip()
                            missing = page.get_by_text("Tesseract не найден.", exact=False)
                            if found == "False":
                                expect(missing).to_be_visible()
                                print("PASS scan preview explains missing optional Tesseract", flush=True)
                            else:
                                expect(missing).to_have_count(0)
                                print("PASS scan preview detects installed Tesseract", flush=True)
                        except Exception:
                            page.screenshot(path=output / "failure.png", full_page=True)
                            print(page.locator("main").inner_text(timeout=3000), flush=True)
                            raise
                    finally:
                        browser.close()
                finally:
                    stop_server(server)
            assert seen == ["publication_materials", "devices_layers", "measurements", "results"], seen
        scan_check(extracted, env, raster)


if __name__ == "__main__":
    main()
