import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from src.utils.metrics import timed_operation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_TECTONIC = PROJECT_ROOT / ".tools" / "tectonic" / "tectonic.exe"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompilationResult:
    pdf_path: Path
    diagnostics: str


class CompilationError(RuntimeError):
    def __init__(self, message: str, diagnostics: str = "") -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


def find_tectonic() -> Path:
    if LOCAL_TECTONIC.is_file():
        return LOCAL_TECTONIC
    executable = shutil.which("tectonic")
    if executable is None:
        raise FileNotFoundError("Tectonic is not installed or available on PATH")
    return Path(executable)


@timed_operation("pdf_compile")
def compile_pdf(
    source: Path,
    destination: Path,
    *,
    compiler: Path | None = None,
    timeout_seconds: float = 300,
) -> CompilationResult:
    if source.suffix.lower() != ".tex" or destination.suffix.lower() != ".pdf":
        raise ValueError("Compilation requires a .tex source and .pdf destination")
    if destination.exists():
        raise FileExistsError("PDF destination already exists")
    if timeout_seconds <= 0:
        raise ValueError("Compilation timeout must be positive")
    source_text = source.read_text(encoding="utf-8")
    from src.documents.resume_tailoring import MARKER, check_tailored_compilation

    if source.name == "tailored_resume.tex" or MARKER in source_text:
        check_tailored_compilation(source)
    executable = (compiler or find_tectonic()).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".resume-build-", dir=destination.parent
    ) as tmp:
        build_dir = Path(tmp)
        build_source = build_dir / "resume.tex"
        build_source.write_text(source_text, encoding="utf-8")
        try:
            result = subprocess.run(
                [
                    str(executable),
                    "--untrusted",
                    "--outdir",
                    str(build_dir),
                    str(build_source),
                ],
                cwd=build_dir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise CompilationError("Tectonic executable was not found") from exc
        except subprocess.TimeoutExpired as exc:
            raise CompilationError("LaTeX compilation timed out") from exc
        diagnostics = result.stdout + result.stderr
        if result.returncode != 0:
            raise CompilationError("LaTeX compilation failed", diagnostics)
        generated = build_dir / "resume.pdf"
        if not generated.is_file() or not generated.read_bytes().startswith(b"%PDF-"):
            raise CompilationError("LaTeX compiler did not generate a valid PDF header")
        os.link(generated, destination)
    if re.search(r"(?im)^(?:warning|error|fontconfig error):", diagnostics):
        logger.warning("LaTeX compilation produced diagnostics that need review")
    return CompilationResult(pdf_path=destination, diagnostics=diagnostics)
