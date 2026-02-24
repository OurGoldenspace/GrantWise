"""
visualize.py — ML visualizations for GrantWise Atlantic
UMAP embedding plot, word cloud, program category breakdown.
All rendered in Streamlit on the Insights page.
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from embeddings.embed import get_chroma_client, get_or_create_collection


# ── Province display helpers ──────────────────────────────────────────────────
PROVINCE_LABELS = {
    'ALL': 'Federal / Pan-Atlantic',
    'NB':  'New Brunswick',
    'NS':  'Nova Scotia',
    'PEI': 'Prince Edward Island',
    'NL':  'Newfoundland & Labrador',
}

PROVINCE_COLORS = {
    'ALL': '#1a5276',
    'NB':  '#27ae60',
    'NS':  '#e67e22',
    'PEI': '#8e44ad',
    'NL':  '#c0392b',
}


def load_chroma_data():
    """Load all embeddings and metadata from ChromaDB."""
    client     = get_chroma_client()
    collection = get_or_create_collection(client)
    if collection.count() == 0:
        return None
    return collection.get(include=['embeddings', 'documents', 'metadatas'])


def render_corpus_stats():
    """Show key metrics about the document corpus."""
    data = load_chroma_data()
    if data is None:
        return

    metadatas = data['metadatas']
    programs  = {m['program_name'] for m in metadatas}
    federal   = sum(1 for m in metadatas if m.get('province') == 'ALL')

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Document Chunks",   len(metadatas))
    col2.metric("Unique Programs",   len(programs))
    col3.metric("Provinces Covered", "4 + Federal")
    col4.metric("Federal Chunks",    federal)


def render_umap_plot():
    """Render an interactive UMAP scatter plot of all program chunks."""
    st.markdown("### 🗺️ Funding Landscape — Program Map")
    st.markdown(
        "Each dot is a chunk of a funding program document. "
        "Dots close together cover similar topics. "
        "Colour shows province or federal coverage."
    )

    data = load_chroma_data()
    if data is None:
        st.warning("No embeddings found. Run the embedding pipeline first.")
        return

    embeddings = np.array(data['embeddings'])
    metadatas  = data['metadatas']

    if len(embeddings) < 5:
        st.warning("Not enough data to generate a map.")
        return

    with st.spinner("Generating map..."):
        try:
            import umap
            reducer = umap.UMAP(
                n_components = 2,
                n_neighbors  = min(15, len(embeddings) - 1),
                min_dist     = 0.1,
                random_state = 42,
            )
            coords = reducer.fit_transform(embeddings)
        except Exception as e:
            st.error(f"UMAP error: {e}")
            return

    df = pd.DataFrame({
        'x':               coords[:, 0],
        'y':               coords[:, 1],
        'program':         [m.get('program_name', '') for m in metadatas],
        'funder':          [m.get('funder', '')        for m in metadatas],
        'category':        [m.get('category', '')      for m in metadatas],
        'province_label':  [PROVINCE_LABELS.get(m.get('province', ''), m.get('province', '')) for m in metadatas],
    })
    df['program_short'] = df['program'].apply(lambda x: x[:55] + '...' if len(x) > 55 else x)

    fig = px.scatter(
        df,
        x          = 'x',
        y          = 'y',
        color      = 'province_label',
        hover_data = {
            'program_short':  True,
            'funder':         True,
            'category':       True,
            'province_label': True,
            'x':              False,
            'y':              False,
        },
        color_discrete_map = {PROVINCE_LABELS[k]: v for k, v in PROVINCE_COLORS.items()},
        labels = {'province_label': 'Coverage', 'program_short': 'Program'},
        title  = "Atlantic Canada Funding Programs — Semantic Map",
    )
    fig.update_traces(marker=dict(size=10, opacity=0.8))
    fig.update_layout(
        plot_bgcolor  = '#f8f9fa',
        paper_bgcolor = 'white',
        height        = 500,
        xaxis         = dict(showticklabels=False, title=''),
        yaxis         = dict(showticklabels=False, title=''),
        legend_title  = "Coverage",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_category_chart():
    """Render bar charts of programs by category and by province."""
    st.markdown("### 📊 Programs by Category and Province")

    data = load_chroma_data()
    if data is None:
        st.warning("No data found.")
        return

    # Deduplicate by program name
    seen, programs = set(), []
    for m in data['metadatas']:
        name = m.get('program_name', '')
        if name not in seen:
            seen.add(name)
            programs.append(m)

    df = pd.DataFrame(programs)
    if df.empty:
        st.warning("No program data available.")
        return

    df['province_label'] = df['province'].map(PROVINCE_LABELS).fillna(df['province'])

    col1, col2 = st.columns(2)

    with col1:
        cat_counts = df['category'].value_counts().reset_index()
        cat_counts.columns = ['Category', 'Programs']
        fig = px.bar(
            cat_counts, x='Category', y='Programs',
            color='Category',
            color_discrete_sequence=['#1a5276','#27ae60','#e67e22','#8e44ad','#c0392b'],
            title=f"By Funding Type ({len(programs)} programs)",
        )
        fig.update_layout(plot_bgcolor='#f8f9fa', paper_bgcolor='white',
                          showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        prov_counts = df['province_label'].value_counts().reset_index()
        prov_counts.columns = ['Province', 'Programs']
        fig2 = px.bar(
            prov_counts, x='Province', y='Programs',
            color='Province',
            color_discrete_map={PROVINCE_LABELS[k]: v for k, v in PROVINCE_COLORS.items()},
            title="By Province Coverage",
        )
        fig2.update_layout(plot_bgcolor='#f8f9fa', paper_bgcolor='white',
                           showlegend=False, height=320)
        st.plotly_chart(fig2, use_container_width=True)


def render_wordcloud():
    """Render a word cloud from all program document text."""
    st.markdown("### ☁️ Most Common Terms Across All Programs")
    st.markdown("Larger words appear more frequently in the funding program documents.")

    data = load_chroma_data()
    if data is None:
        st.warning("No data found.")
        return

    all_text = ' '.join(data['documents'])

    stopwords = {
        'the','a','an','and','or','but','in','on','at','to','for','of',
        'with','by','from','as','is','are','was','were','be','been',
        'being','have','has','had','do','does','did','will','would',
        'could','should','may','might','must','can','that','this',
        'these','those','it','its','their','they','them','we','our',
        'you','your','he','she','his','her','not','no','more','also',
        'such','other','any','all','which','who','what','when','where',
        'how','if','than','into','through','during','including','up',
        'out','about','program','programs','funding','fund','grant',
        'grants','canada','canadian','government','apply','application',
        'eligible','eligibility','support','provides','provide',
        'atlantic','businesses','business','organization','organizations',
        'new','brunswick','nova','scotia','prince','edward','island',
        'newfoundland','labrador','including','available','please',
    }

    wc = WordCloud(
        width=800, height=380,
        background_color='white',
        colormap='Blues',
        stopwords=stopwords,
        max_words=80,
        min_font_size=10,
        collocations=False,
    ).generate(all_text)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    plt.tight_layout(pad=0)
    st.pyplot(fig)
    plt.close()