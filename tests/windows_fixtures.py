"""Loopback KIE responses and a newly generated paper for release acceptance."""

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import ip_address
import json
from pathlib import Path
import ssl
from threading import Thread

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import pymupdf


PAPER_TITLE = "Thin-film perovskite solar cells"
PAPER_RESULT = "The measured PCE reached 22.4%."


def synthetic_paper(name):
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y, size, line in (
            (63, 22, PAPER_TITLE),
            (121, 13, "Experimental methods"),
            (152, 12, "We fabricated single-junction thin-film solar cells."),
            (170, 12, "The planar n-i-p devices were fabricated on FTO."),
            (226, 13, "Results"),
            (256, 12, PAPER_RESULT),
        ):
            page.insert_text((48, y), line, fontsize=size)
        pdf.set_metadata({"title": name})
        return pdf.tobytes()


def certificate(directory):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "SciExtract release test")])
    now = datetime.now(UTC)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip_address("127.0.0.1"))]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .sign(key, hashes.SHA256()))
    certfile, keyfile = directory / "kie-cert.pem", directory / "kie-key.pem"
    certfile.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    keyfile.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                         serialization.NoEncryption()))
    return certfile, keyfile


@contextmanager
def mock_kie(directory: Path):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            request = json.loads(body["input"][1]["content"][0]["text"])
            stage = body["text"]["format"]["schema"]["title"].removeprefix("Pass_")
            server.calls.append((request["publication_id"], stage))
            status = 200
            if self.headers.get("Authorization") != "Bearer synthetic-test-key":
                status, response = 401, {"error": {"message": "Invalid API key"}}
            elif server.fail_results and stage == "results":
                status, response = 402, {"error": {"message": "Payment required"}}
            else:
                output = self.answer(stage, request)
                response = {"status": "completed", "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": json.dumps(output)},
                ]}]}
            raw = json.dumps(response).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        @staticmethod
        def answer(stage, request):
            if stage == "publication_materials":
                return {"Publication": [{"title": PAPER_TITLE}] if request.get("part", {}).get("number", 1) == 1 else [],
                        "Material": []}
            if stage == "devices_layers":
                return {"Device": [], "Layer": []}
            if stage == "measurements":
                return {"Measurement": []}
            source = next((block for block in request["blocks"] if "22.4%" in (
                (block.get("text") or "") + (block.get("text_pdf") or "")
            )), None)
            return {"Result": [{
                "result_id": "R1", "metric_name": "PCE", "raw_value": "28.7" if server.dispute else "22.4",
                "raw_unit": "%", "result_origin": "primary", "extraction_status": "extracted",
                "source_page": source["page"], "provenance": {"source_block_ids": [source["block_id"]]},
            }] if source else []}

        def log_message(self, _format, *_arguments):
            pass

    certfile, keyfile = certificate(directory)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.calls = []
        server.fail_results = False
        server.dispute = False
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(certfile, keyfile)
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        server.url = f"https://127.0.0.1:{server.server_port}/openai/v1"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server, certfile
        finally:
            server.shutdown()
            thread.join()
