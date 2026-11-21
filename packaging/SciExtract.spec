from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

root = Path(SPECPATH).parent

analysis = Analysis(
    [str(root / "launch_sciextract.py")],
    pathex=[str(root)],
    datas=[
        *collect_data_files("streamlit"),
        *copy_metadata("streamlit"),
        *collect_data_files("pint"),
        *copy_metadata("pint"),
        *copy_metadata("pymupdf"),
        (str(root / "app" / "main.py"), "app"),
        (str(root / "app" / "assets"), "app/assets"),
        (str(root / "app" / "style.css"), "app"),
        (str(root / ".streamlit" / "config.toml"), ".streamlit"),
        (str(root / "domains" / "solar" / "rules.yaml"), "domains/solar"),
        (str(root / "domains" / "rag" / "rules.yaml"), "domains/rag"),
    ],
    hiddenimports=["app.main", "domains.solar", "domains.rag",
                   "streamlit.runtime.scriptrunner.magic_funcs"],
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz, analysis.scripts, [],
    exclude_binaries=True, name="SciExtract", console=True, upx=False,
)
bundle = COLLECT(exe, analysis.binaries, analysis.datas, name="SciExtract", upx=False)
