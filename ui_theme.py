"""Shared visual theme for the RetinaAI Streamlit application.

This module changes presentation only. It does not alter data, model,
preprocessing, prediction, or evaluation logic.
"""

import streamlit as st


def apply_theme():
    st.markdown(
        """
        <style>
        :root {
            --retina-rose: #E99A9C;
            --retina-rose-soft: #FCEBED;
            --retina-coral: #D94F40;
            --retina-terracotta: #B56559;
            --retina-burgundy: #8D3028;
            --retina-deep: #590D05;
            --retina-ink: #17252B;
            --retina-muted: #70413D;
            --retina-paper: #FFFAF9;
        }

        .stApp { background: linear-gradient(180deg, #FFFAF9 0%, #FFF7F5 100%); color: var(--retina-ink); }
        [data-testid="stHeader"] { background: rgba(255,250,249,.88); }
        [data-testid="stSidebar"] { background: #FCEBED; border-right: 1px solid #F1D0D0; }
        [data-testid="stSidebar"] * { color: var(--retina-ink); }
        [data-testid="stSidebarNav"] { padding-top: 1rem; }

        h1, h2, h3 { color: var(--retina-deep) !important; letter-spacing: -0.025em; }
        h1 { font-weight: 800 !important; }
        h2, h3 { font-weight: 700 !important; }
        p, label, .stMarkdown { color: var(--retina-ink); }

        [data-testid="stMetric"] {
            background: #FFFFFF; border: 1px solid #F1D0D0; border-radius: 16px;
            padding: 16px 18px; box-shadow: 0 5px 18px rgba(89,13,5,.045);
        }
        [data-testid="stMetricLabel"] { color: var(--retina-muted) !important; }
        [data-testid="stMetricValue"] { color: var(--retina-deep) !important; font-weight: 800; }

        .stButton > button, .stDownloadButton > button {
            background: var(--retina-burgundy); color: white; border: 1px solid var(--retina-burgundy);
            border-radius: 12px; padding: .55rem 1.1rem; font-weight: 650;
            transition: .18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: var(--retina-deep); color: white; border-color: var(--retina-deep);
            transform: translateY(-1px);
        }
        .stButton > button:focus, .stDownloadButton > button:focus { box-shadow: 0 0 0 .2rem rgba(217,79,64,.18); }

        [data-testid="stFileUploader"] section {
            background: #FFFFFF; border: 1px dashed #D99597; border-radius: 16px;
        }
        [data-testid="stExpander"] { background: #FFFFFF; border: 1px solid #F1D0D0; border-radius: 14px; }
        [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #F1D0D0; border-radius: 12px; overflow: hidden; }
        [data-testid="stAlert"] { border-radius: 14px; }
        hr { border-color: #F1D0D0 !important; }
        a { color: var(--retina-coral) !important; }
        ::selection { background: #F6C5C6; color: #590D05; }

        .retina-hero {
            background: linear-gradient(120deg, #590D05 0%, #8D3028 58%, #B56559 100%);
            color: #FFFFFF; padding: 2rem 2.2rem; border-radius: 22px;
            box-shadow: 0 12px 30px rgba(89,13,5,.14); margin: .4rem 0 1.5rem 0;
        }
        .retina-hero h1, .retina-hero h2, .retina-hero p { color: #FFFFFF !important; }
        .retina-hero p { opacity: .92; margin-bottom: .2rem; }
        .retina-card {
            background: #FFFFFF; border: 1px solid #F1D0D0; border-radius: 18px;
            padding: 1.2rem 1.25rem; min-height: 150px;
            box-shadow: 0 6px 20px rgba(89,13,5,.045); margin-bottom: .7rem;
        }
        .retina-card h3 { margin-top: 0; color: #8D3028 !important; }
        .retina-card p { color: #70413D; margin-bottom: 0; }
        .retina-kicker { color: #F6C5C6; text-transform: uppercase; letter-spacing: .13em; font-size: .78rem; font-weight: 750; }
        </style>
        """,
        unsafe_allow_html=True,
    )
