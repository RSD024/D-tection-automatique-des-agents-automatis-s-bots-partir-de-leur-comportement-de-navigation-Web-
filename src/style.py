"""Habillage visuel de l'application."""
import plotly.express as px
import plotly.io as pio
import streamlit as st

CSS = """
<style>
[data-testid="stMain"] h1 { border-bottom: 3px solid #0F6E8C; padding-bottom: .4rem; }
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #D5E0E9;
    border-left: 5px solid #0F6E8C;
    border-radius: 6px;
    padding: .8rem 1rem;
}
</style>
"""


def apply_style():
    colors = ["#0F6E8C", "#E4572E", "#F2A93B", "#5B8C5A", "#6C5B9E", "#8A99A8"]
    pio.templates.default = "plotly_white"
    pio.templates["plotly_white"].layout.piecolorway = colors
    px.defaults.color_discrete_sequence = colors
    st.markdown(CSS, unsafe_allow_html=True)