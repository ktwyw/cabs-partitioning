"""Repository hygiene: pyflakes, version consistency, CommonMark/GitHub-MathJax, and executed notebooks."""
import io
import json
import pathlib
import re

from markdown_it import MarkdownIt
from pyflakes.api import checkPath
from pyflakes.reporter import Reporter

import cabs_partition as cp

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _strip_code(text: str) -> str:
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return re.sub(r"`[^`\n]+`", "", text)


def _markdown_math_issues(label: str, text: str, md: MarkdownIt) -> list[str]:
    issues = []
    for idx, para in enumerate(text.split("\n\n")):
        if para.lstrip().startswith("```"):
            continue
        rendered = md.render(para)
        for match in re.finditer(r"<(em|strong)>(.*?)</\1>", rendered, re.S):
            if "$" in match.group(2):
                issues.append(f"{label} paragraph {idx}: CommonMark <{match.group(1)}> swallowed '$': {match.group(2)!r}")
    no_code = _strip_code(text)
    if re.search(r"\\operatorname\b", no_code):
        issues.append(f"{label}: uses \\operatorname (disallowed by GitHub MathJax)")
    for match in re.finditer(r"\$[^$\n]+\$\)", no_code):
        issues.append(f"{label}: inline math ending before ')': {match.group(0)!r}")
    for match in re.finditer(r"\(\$", no_code):
        issues.append(f"{label}: inline math starting after '(': {no_code[match.start():match.start() + 24]!r}")
    if re.search(r"\\,\(", no_code):
        issues.append(f"{label}: uses '\\,(' inside math")
    return issues


def test_pyflakes_clean():
    out, err = io.StringIO(), io.StringIO()
    reporter = Reporter(out, err)
    targets = (
        list((ROOT / "cabs_partition").glob("*.py"))
        + list((ROOT / "tests").glob("*.py"))
        + [ROOT / "docs" / "make_figures.py"]
    )
    warnings = sum(checkPath(str(path), reporter) for path in targets)
    assert warnings == 0, f"pyflakes issues:\n{out.getvalue()}{err.getvalue()}"


def test_version_and_author_metadata_consistency():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f'version = "{cp.__version__}"' in pyproject
    assert f"version: {cp.__version__}" in citation
    assert f"## {cp.__version__}" in changelog
    for doc in (citation, readme):
        assert "School of Engineering, Nazarbayev University, Astana, Kazakhstan" in doc
        assert "School of Engineering and Digital Sciences" not in doc
        assert "0000-0002-8488-9833" in doc
        assert "https://research.nu.edu.kz/en/persons/yanwei-wang/" in doc


def test_markdown_and_notebook_math_rendering_hygiene():
    md = MarkdownIt("commonmark")
    issues = []
    for rel in ("README.md", "CHANGELOG.md", "docs/ellipsoid_theory.md"):
        issues.extend(_markdown_math_issues(rel, (ROOT / rel).read_text(encoding="utf-8"), md))
    for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        rel = nb_path.relative_to(ROOT).as_posix()
        expected_exec = 1
        for idx, cell in enumerate(nb["cells"]):
            src = "".join(cell["source"])
            if cell["cell_type"] == "markdown":
                issues.extend(_markdown_math_issues(f"{rel}#cell{idx}", src, md))
            elif cell["cell_type"] == "code":
                if cell.get("execution_count") != expected_exec:
                    issues.append(f"{rel}#cell{idx}: expected execution_count={expected_exec}, got {cell.get('execution_count')}")
                expected_exec += 1
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        issues.append(f"{rel}#cell{idx}: stored error output {out.get('ename')}")
                    if out.get("output_type") == "stream" and out.get("name") == "stderr":
                        issues.append(f"{rel}#cell{idx}: stored stderr output {''.join(out.get('text', []))!r}")
                for line_no, line in enumerate(src.splitlines(), 1):
                    if "$" in line and "\\\\" in line:
                        issues.append(f"{rel}#cell{idx}:L{line_no}: non-raw double-backslash math string: {line.strip()}")
                    if "$" in line and any(ch in line for ch in ("\t", "\x08", "\x0c")):
                        issues.append(f"{rel}#cell{idx}:L{line_no}: control character inside math string")
                if "plt.subplots" in src:
                    has_png = any("image/png" in out.get("data", {}) for out in cell.get("outputs", []))
                    if not has_png:
                        issues.append(f"{rel}#cell{idx}: plotting cell missing image/png output")
    assert not issues, "\n".join(issues)
