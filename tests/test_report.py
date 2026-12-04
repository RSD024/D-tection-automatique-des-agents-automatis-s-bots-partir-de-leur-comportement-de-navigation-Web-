"""
Tests unitaires : tableau de bord HTML et benchmark CSV du dossier reports/.
"""

import json
import re
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest

from src.utils import REPORTS_DIR, TEAM_MEMBERS

HTML_PATH = REPORTS_DIR / "bot_detector_report.html"
TEMPLATE = HTML_PATH.parent.parent / "src" / "report_template.html"


@pytest.fixture(scope="module")
def html():
    return HTML_PATH.read_text(encoding="utf8")


@pytest.fixture(scope="module")
def raw_data(html):
    m = re.search(r"const RAW_DATA = (\{.*?\});\n", html, flags=re.S)
    return json.loads(m.group(1))


class _Structure(HTMLParser):
    """Compte les <div> et relève la profondeur d'ouverture de chaque panneau d'onglet."""

    def __init__(self):
        super().__init__()
        self.depth, self.panels, self.ids = 0, {}, []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "div":
            if "tab-panel" in a.get("class", ""):
                self.panels[a["id"]] = self.depth
            self.depth += 1

    def handle_endtag(self, tag):
        if tag == "div":
            self.depth -= 1


def test_no_unfilled_placeholders(html):
    """Aucun marqueur @@...@@ du gabarit ne subsiste."""
    assert "@@" not in html


def test_html_structure_balanced(html):
    """Les <div> sont équilibrés et tous les panneaux d'onglets sont au même niveau."""
    p = _Structure()
    p.feed(html)
    assert p.depth == 0
    assert len(set(p.panels.values())) == 1, p.panels
    assert len(p.ids) == len(set(p.ids)), "ids dupliqués"


def test_every_js_element_exists(html):
    """Chaque getElementById du JavaScript cible un id présent dans la page (régression : conteneur manquant)."""
    ids = set(re.findall(r'id="([^"]+)"', html))
    used = set(re.findall(r"getElementById\('([^']+)'\)", html)) | set(re.findall(r"renderList\('([^']+)'", html))
    assert used - ids == set()


def test_tabs_match_panels(html):
    """Chaque bouton d'onglet ouvre un panneau existant, et inversement."""
    tabs = set(re.findall(r'class="tab-btn[^"]*" onclick="switchTab\(\'([^\']+)\'\)', html))
    panels = set(re.findall(r'id="(tab-[a-z-]+)" class="tab-panel', html))
    assert tabs == panels and len(tabs) == 10


def test_team_members_displayed(html):
    """Les membres de l'équipe figurent dans l'en-tête et le pied de page."""
    for member in TEAM_MEMBERS:
        assert html.count(member) >= 2, member


def test_no_personal_name_leak(html):
    """Le rapport ne contient pas d'identifiant personnel hors membres de l'équipe."""
    assert "nihad" not in html.lower()


def test_embedded_data_schema(raw_data):
    """2 scénarios x 9 modèles, avec les clés attendues par le JavaScript."""
    assert set(raw_data) == {"full", "no_rate"}
    keys = {"accuracy", "precision", "recall", "f1_score", "f1_macro", "roc_auc", "ap", "fit_time", "tier", "type",
            "confusion_matrix", "roc_curve", "pr_curve", "feature_importances"}
    for scen in raw_data.values():
        assert len(scen) == 9
        for m in scen.values():
            assert keys <= set(m)
            assert 0 <= m["f1_score"]["mean"] <= 1


def test_confusion_matrices_cover_training_set(raw_data):
    """Chaque matrice cumulée porte sur les 24 000 sessions d'entraînement (somme des 5 plis de test)."""
    for scen in raw_data.values():
        for m in scen.values():
            assert np.sum(m["confusion_matrix"]) == 24_000


def test_zero_r_predicts_only_bots(raw_data):
    """Zero-R ne prédit jamais « humain » : aucun vrai négatif, aucun faux négatif."""
    cm = raw_data["full"]["Zero-R (Majoritaire)"]["confusion_matrix"]
    assert cm[0][0] == 0 and cm[1][0] == 0 and cm[1][1] == 14_000


def test_curves_are_well_formed(raw_data):
    """ROC monotone de (0, 0) à (1, 1) sur 101 points ; PR dans [0, 1]."""
    for scen in raw_data.values():
        for m in scen.values():
            fpr, tpr = np.array(m["roc_curve"]["fpr"]), np.array(m["roc_curve"]["tpr"])
            assert len(fpr) == len(tpr) == 101
            assert (np.diff(tpr) >= -1e-9).all() and tpr[-1] == pytest.approx(1.0)
            assert np.all((np.array(m["pr_curve"]["precision"]) >= 0) & (np.array(m["pr_curve"]["precision"]) <= 1))


def test_hierarchy_order_of_scores(raw_data):
    """Aléatoire < Zero-R en accuracy ; One-R > Zero-R ; Random Forest ≥ One-R en F1."""
    full = raw_data["full"]
    assert full["Aléatoire (Uniform)"]["accuracy"]["mean"] < full["Zero-R (Majoritaire)"]["accuracy"]["mean"]
    assert full["One-R (1 Règle)"]["f1_score"]["mean"] > full["Zero-R (Majoritaire)"]["f1_score"]["mean"]
    assert full["Random Forest (RF)"]["f1_score"]["mean"] >= full["One-R (1 Règle)"]["f1_score"]["mean"]


def test_no_rate_scenario_removes_the_feature(raw_data):
    """Sans requests_per_minute, l'importance de cette variable n'existe plus dans le scénario."""
    assert "requests_per_minute" in raw_data["full"]["Random Forest (RF)"]["feature_importances"]
    assert "requests_per_minute" not in raw_data["no_rate"]["Random Forest (RF)"]["feature_importances"]


def test_csv_matches_embedded_data(raw_data):
    """Le CSV et le HTML contiennent exactement les mêmes moyennes."""
    df = pd.read_csv(REPORTS_DIR / "bot_detector_report.csv")
    assert len(df) == 18
    for _, r in df.iterrows():
        assert raw_data[r["Scenario"]][r["Model"]]["f1_score"]["mean"] == pytest.approx(r["F1_Mean"], abs=1e-4)


def test_template_has_all_placeholders():
    """Le gabarit contient les marqueurs que le générateur remplit."""
    t = TEMPLATE.read_text(encoding="utf8")
    for marker in ["@@RAW_DATA@@", "@@PROFILE@@", "@@EXTRA@@", "@@TEAM@@", "@@KPI_N@@"]:
        assert marker in t
