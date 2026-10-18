"""Simple demo page.   Run:  streamlit run app/streamlit_app.py"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bns_rag.answer.generate import DISCLAIMER, answer

st.set_page_config(page_title="BNS RAG", page_icon="⚖️")
st.title("⚖️ Ask India's new criminal laws")
st.caption("Bharatiya Nyaya Sanhita (BNS) · Bharatiya Nagarik Suraksha Sanhita (BNSS) · "
           "Bharatiya Sakshya Adhiniyam (BSA). Answers cite the exact section.")

examples = ["What is the punishment for murder?", "What replaced IPC 302?",
            "When can police arrest without a warrant?", "Is an electronic record valid evidence?",
            "How do I file an income tax return?"]
pick = st.selectbox("Try an example, or type your own below", [""] + examples)
question = st.text_input("Your question", value=pick, max_chars=500)

if question:
    with st.spinner("Searching the laws..."):
        a = answer(question)
    st.markdown(a.answer)
    if a.sources:
        st.subheader("Sources")
        for h in a.sources:
            old = f" · formerly {', '.join(h.old_sections)}" if h.old_sections else ""
            with st.expander(f"{h.ref} — {h.title or 'Section ' + str(h.section)}{old}"):
                st.caption(f"Chapter {h.chapter}: {h.chapter_name} · page {h.page}")
                st.write(h.content)
    st.info(DISCLAIMER)
