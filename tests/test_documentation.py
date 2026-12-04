"""
Tests unitaires : livrables documentaires (rapport LaTeX, source R Markdown, README) et règles du projet.
"""

import re
import shutil
import subprocess

import pytest

from src.utils import FEATURE_COLS, FIGURES_DIR, ROOT, TEAM_MEMBERS

LATEX = ROOT / "latex"


def _read(path):
    return path.read_text(encoding="utf8")


def test_latex_sources_exist():
    """main.tex, la page de garde et les chapitres générés sont présents."""
    assert (LATEX / "main.tex").exists() and (LATEX / "cover.tex").exists()
    chapters = sorted((LATEX / "chapters").glob("[0-9][0-9]_*.tex"))
    assert len(chapters) >= 12
    included = re.findall(r"\\input\{chapters/([^}]+)\}", _read(LATEX / "chapters" / "all.tex"))
    assert included == [c.stem for c in chapters]


def test_team_on_cover_and_every_page_footer():
    """Les 5 membres figurent sur la page de garde et dans le pied de page défini pour toutes les pages."""
    cover, main = _read(LATEX / "cover.tex"), _read(LATEX / "main.tex")
    for member in TEAM_MEMBERS:
        assert member in cover, f"{member} absent de la page de garde"
        assert member in main, f"{member} absent du pied de page"
    assert main.count("\\fancyfoot[L]{\\small Équipe : \\equipe}") >= 2        # styles « plain » et « fancy »
    assert "\\fancypagestyle{plain}" in main                                    # pages d'ouverture incluses


def test_all_included_figures_exist():
    """Chaque image incluse dans le rapport existe dans docs/figures/."""
    files = [LATEX / "cover.tex"] + sorted((LATEX / "chapters").glob("*.tex"))
    names = {n for f in files for n in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", _read(f))}
    assert len(names) >= 20
    missing = [n for n in names if not (FIGURES_DIR / n).exists()]
    assert missing == []


def test_report_pdf_within_page_limit():
    """Le PDF compilé existe et ne dépasse pas 40 pages."""
    pdf = ROOT / "docs" / "Rapport_MiniProject.pdf"
    assert pdf.exists() and pdf.stat().st_size > 100_000
    if shutil.which("pdfinfo"):
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        assert 20 <= pages <= 40


def test_no_markdown_report():
    """Le rapport n'est fourni qu'en LaTeX / PDF (pas de RAPPORT.md)."""
    assert not (ROOT / "RAPPORT.md").exists()


def test_docs_folder_content():
    """Le dossier docs/ ne contient que le rapport PDF, les références et les figures."""
    assert {p.name for p in (ROOT / "docs").iterdir()} == {"Rapport_MiniProject.pdf", "references.bib", "figures"}


def test_no_personal_identifier_in_deliverables():
    """Aucun identifiant personnel d'un étudiant dans les livrables ; seuls les membres d'équipe figurent."""
    forbidden = ["ni" + "had", "tahra" + "oui"]          # construit à l'exécution pour ne pas écrire le nom en clair
    targets = [ROOT / "README.md", ROOT / "LICENSE",
               *LATEX.glob("*.tex"), *(LATEX / "chapters").glob("*.tex"), *(ROOT / "src").glob("*.py"),
               *(ROOT / "src").glob("*.html"), *(ROOT / "scripts").glob("*.py"), *(ROOT / "reports").glob("*.html")]
    for f in targets:
        text = _read(f).lower()
        assert not any(w in text for w in forbidden), f


def test_readme_documents_commands():
    """Le README décrit l'exécution, les tests et les dossiers docs/ et reports/."""
    readme = _read(ROOT / "README.md")
    for needle in ["pytest tests/", "generate_report.py", "docs/", "reports/", "tests/", "pip install -r requirements.txt"]:
        assert needle in readme, needle


def test_readme_has_roles_matrix_and_results():
    """Le README contient la matrice nominative des rôles (les 5 membres) et la synthèse des résultats."""
    readme = _read(ROOT / "README.md")
    assert "Matrice des rôles" in readme and "Synthèse des résultats" in readme
    for member in TEAM_MEMBERS:
        assert readme.count(member) >= 1


def test_streamlit_app_parses_and_uses_all_features():
    """L'application Streamlit est syntaxiquement valide et manipule les 11 variables d'entrée."""
    import ast
    src = _read(ROOT / "src" / "app.py")
    ast.parse(src)
    assert "st.set_page_config" in src
    for feat in FEATURE_COLS:
        assert feat in src, feat
