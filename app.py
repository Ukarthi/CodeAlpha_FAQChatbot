import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Questions and answers
questions = [
    "What is AI?",
    "What is Python?",
    "What is Machine Learning?",
    "What is Streamlit?",
    "What is NLP?"
]

answers = [
    "AI means Artificial Intelligence.",
    "Python is a programming language.",
    "Machine Learning is a branch of AI.",
    "Streamlit is used to build web apps in Python.",
    "NLP means Natural Language Processing."
]

# Streamlit UI
st.title(" FAQ Chatbot")

user_input = st.text_input("Ask your question:")

if st.button("Get Answer"):

    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(questions + [user_input])

    similarity = cosine_similarity(vectors[-1], vectors[:-1])

    index = similarity.argmax()

    st.success(answers[index])