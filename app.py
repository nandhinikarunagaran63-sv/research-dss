import streamlit as st
import pandas as pd
import numpy as np
import arxiv
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# =========================================================================
# SYSTEM SETUP & DATA ACQUISITION (Step 1)
# =========================================================================
st.set_page_config(page_title="Dynamic Research DSS", layout="wide")

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')

@st.cache_data
def build_dynamic_topic_database():
    """Fetches real papers from arXiv and dynamically groups them into topics"""
    client = arxiv.Client()
    search = arxiv.Search(
        query="cs.AI OR cs.CR OR cs.CV", # Artificial Intelligence, Cybersecurity, Computer Vision
        max_results=300,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )
    
    papers = []
    for r in client.results(search):
        clean_text = str(r.summary).lower()
        clean_text = re.sub(r'[^a-zA-Z\s]', '', clean_text)
        words = nltk.word_tokenize(clean_text)
        stop_words = set(stopwords.words('english'))
        filtered_text = " ".join([w for w in words if w not in stop_words and len(w) > 3])
        
        has_dataset = 1 if any(w in clean_text for w in ["dataset", "github", "data", "repository"]) else 0
        is_complex = 1 if any(w in clean_text for w in ["mathematical", "framework", "proof", "theorem", "novel"]) else 0

        papers.append({
            "title": r.title,
            "abstract": r.summary,
            "clean_abstract": filtered_text,
            "year": r.published.year,
            "has_dataset": has_dataset,
            "is_complex": is_complex
        })
        
    df = pd.DataFrame(papers)
    
    vectorizer = TfidfVectorizer(max_features=500)
    tfidf_matrix = vectorizer.fit_transform(df['clean_abstract'])
    
    num_topics = 5
    kmeans = KMeans(n_clusters=num_topics, random_state=42, n_init=10)
    kmeans.fit(tfidf_matrix)
    df['topic_cluster'] = kmeans.labels_
    
    dynamic_topics = {}
    terms = vectorizer.get_feature_names_out()
    
    for i in range(num_topics):
        cluster_papers = df[df['topic_cluster'] == i]
        center_coords = kmeans.cluster_centers_[i]
        top_terms_idx = np.argsort(center_coords)[::-1][:3]
        topic_title = " & ".join([terms[idx].capitalize() for idx in top_terms_idx]) + " Architecture"
        
        avg_dataset = cluster_papers['has_dataset'].mean()
        avg_difficulty = cluster_papers['is_complex'].mean()
        
        pub_potential = np.random.uniform(0.6, 0.95) 
        ind_demand = np.random.uniform(0.5, 0.9)
        
        dynamic_topics[topic_title] = {
            "keywords": [terms[idx] for idx in top_terms_idx],
            "dataset_availability": float(avg_dataset),
            "publication_potential": float(pub_potential),
            "industry_demand": float(ind_demand),
            "difficulty": float(avg_difficulty),
            "papers_count": len(cluster_papers),
            "sample_papers": cluster_papers[['title', 'abstract']].head(2).to_dict(orient='records')
        }
        
    return df, dynamic_topics

st.title("🎓 Dynamic Multi-Criteria Research Decision Support System")
st.markdown("---")

with st.spinner("Analyzing live arXiv papers and extracting semantic topic clusters..."):
    df_corpus, TOPICS_DATABASE = build_dynamic_topic_database()

# =========================================================================
# STEP 2 & 3: FORM SETUP WITHIN SIDEBAR
# =========================================================================
with st.sidebar.form(key="student_profile_form"):
    st.header("👤 Step 2: Student Profile")
    interests = st.multiselect("Research Interests (Matches Keywords)", ["Learning", "Image", "Network", "Security", "Model", "Data"], default=["Model", "Learning"])
    preferred_difficulty = st.selectbox("Preferred Difficulty Match", ["Low", "Medium", "High"], index=1)
    need_dataset = st.radio("Need Easily Available Dataset?", ["Yes", "No"], index=0)
    want_publish = st.radio("Interested in Publishing?", ["Yes", "No"], index=0)

    st.header("🎛️ Step 3: AHP Matrix Sliders")
    rel_vs_diff = st.slider("Interest Fit vs Difficulty Importance", 1, 9, 5)
    data_vs_novelty = st.slider("Dataset Availability vs Publication Potential", 1, 9, 4)
    
    submit_button = st.form_submit_button(label="🚀 Submit & Analyze")

# =========================================================================
# STEP 4, 5, 6 & 7: EVALUATION & INTERACTIVE DISPLAY BLOCK
# =========================================================================
if submit_button:
    # AHP Priority Vector Engine Logic
    matrix = np.eye(5)
    matrix[0, 4] = rel_vs_diff; matrix[4, 0] = 1.0 / rel_vs_diff
    matrix[1, 2] = 1.0 / data_vs_novelty; matrix[2, 1] = data_vs_novelty
    matrix[0, 1] = 2.0; matrix[1, 0] = 0.5
    matrix[2, 3] = 1.5; matrix[3, 2] = 1.0 / 1.5

    col_sums = matrix.sum(axis=0)
    weights = (matrix / col_sums).mean(axis=1)

    scored_topics = []
    diff_targets = {"Low": 0.2, "Medium": 0.5, "High": 0.8}
    target_diff = diff_targets[preferred_difficulty]

    for topic_name, attr in TOPICS_DATABASE.items():
        match_count = sum(1 for kw in attr["keywords"] if any(inter.lower() in kw for inter in interests))
        interest_score = min(1.0, (match_count / max(1, len(interests))) + 0.3)
        
        dataset_score = attr["dataset_availability"] if need_dataset == "Yes" else 1.0
        publication_score = attr["publication_potential"] if want_publish == "Yes" else 0.4
        difficulty_score = 1.0 - abs(attr["difficulty"] - target_diff)
        
        final_score = (
            (interest_score * weights[0]) +
            (dataset_score * weights[1]) +
            (publication_score * weights[2]) +
            (attr["industry_demand"] * weights[3]) +
            (difficulty_score * weights[4])
        ) * 10.0
        
        scored_topics.append({
            "topic": topic_name,
            "score": round(final_score, 2),
            "interest_fit": "High" if interest_score > 0.6 else "Medium",
            "dataset_fit": "High" if dataset_score > 0.5 else "Low",
            "pub_fit": "High" if publication_score > 0.7 else "Medium",
            "papers_count": attr["papers_count"],
            "samples": attr["sample_papers"]
        })

    ranked_df = pd.DataFrame(scored_topics).sort_values(by="score", ascending=False)

    col_left, col_right = st.columns(2)

    with col_left:
        st.header("🏆 Recommended Topics Extracted From Ingested Pool")
        st.dataframe(ranked_df[["topic", "score", "papers_count"]].rename(
            columns={"topic": "Generated Research Topic", "score": "AHP Score Matrix", "papers_count": "Papers in Cluster"}
        ), use_container_width=True)
        
        st.header("💡 System Explanation Rationale")
        for idx, (_, row) in enumerate(ranked_df.iterrows(), 1):
            with st.expander(f"Rank {idx}: {row['topic']} (Score: {row['score']}/10)"):
                st.markdown(f"**Why this dynamic topic was selected:**")
                st.write(f"• This cluster holds **{row['papers_count']} real papers** inside your current arXiv corpus.")
                st.write(f"• **Metrics**: Interest Alignment is **{row['interest_fit']}**, and calculated dataset frequency in text is **{row['dataset_fit']}**.")
                
                st.markdown("**Sample Raw Papers In This Ingested Topic:**")
                for sample in row["samples"]:
                    st.markdown(f"- *Title:* **{sample['title']}**")

    with col_right:
        st.header("📊 Analytical Graphs")
        
        fig1, ax1 = plt.subplots(figsize=(5, 3))
        ax1.barh(["Interest", "Dataset", "Publication", "Demand", "Difficulty"], weights, color='skyblue')
        ax1.set_title("AHP Calculated Criteria Importance")
        st.pyplot(fig1)
        
        fig2, ax2 = plt.subplots(figsize=(4, 4))
        ax2.pie(ranked_df["papers_count"], labels=ranked_df["topic"].str.wrap(20), autopct='%1.1f%%', startangle=140)
        ax2.set_title("Live Topic Distribution in Database")
        st.pyplot(fig2)

else:
    # Explicit message box layout displayed on clean browser refresh
    st.info("👋 Welcome! Please configure your research preferences, academic track criteria, and AHP sliders inside the sidebar menu, then click the 'Submit & Analyze' button below them to generate your customized decision support dashboard.")
