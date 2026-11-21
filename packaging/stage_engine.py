"""Stage the Windows CPython runtime and the PDF processing engine for SciExtract."""

from pathlib import Path
import hashlib
import shutil
import subprocess
import sys


def stage_engine(project: Path, destination: Path, crt: Path) -> None:
    runtime = Path(sys.base_prefix)
    destination.mkdir()
    for name in ("DLLs", "Lib"):
        shutil.copytree(runtime / name, destination / name,
                        ignore=shutil.ignore_patterns("site-packages", "__pycache__"))
    for source in (runtime / "python.exe", runtime / "LICENSE.txt", *runtime.glob("*.dll")):
        shutil.copy2(source, destination)
    for dll in crt.glob("*.dll"):
        shutil.copy2(dll, destination)
    shutil.copy2(project / ".env.example", destination)

    python = destination / "python.exe"
    subprocess.run([python, "-I", "-c",
                    "import pathlib, sys; assert pathlib.Path(sys.prefix) == pathlib.Path(sys.executable).parent"],
                   check=True)
    subprocess.run([python, "-I", "-m", "ensurepip"], check=True)
    subprocess.run([python, "-I", "-m", "pip", "install", "--no-compile",
                    "-c", project / "constraints.txt", project, "onnxruntime"], check=True)
    subprocess.run([python, "-I", "-m", "pip", "check"], cwd=destination, check=True)
    subprocess.run([python, "-I", "-c", "import docling.document_converter, onnxruntime, openai, rapidocr, torch"],
                   cwd=destination, check=True)
    subprocess.run([python, "-I", "-c",
                    "from pathlib import Path; from docling.utils.model_downloader import download_models; "
                    "download_models(Path('models'), with_code_formula=False, with_picture_classifier=False, "
                    "rapidocr_models=['onnxruntime:ch'])"], cwd=destination, check=True)
    subprocess.run([python, "-I", destination / "Lib" / "site-packages" / "cli.py", "--help"],
                   cwd=destination, check=True)


def create_zip(distribution: Path) -> None:
    base = distribution.parent / "SciExtract-Windows"
    archive = Path(shutil.make_archive(str(base), "zip", root_dir=distribution))
    with archive.open("rb") as handle:
        sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{sha256}  {archive.name}\n", encoding="ascii")
    print(f"SHA-256 {sha256}  {archive.name}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "zip":
        create_zip(Path(sys.argv[2]).resolve())
    else:
        stage_engine(Path(__file__).resolve().parents[1], Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
