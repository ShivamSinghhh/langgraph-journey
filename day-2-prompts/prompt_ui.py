import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import load_prompt
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model ="gpt-4o-mini")

st.header("Research Assistant tool")

paper_input = st.selectbox("Select a Research Paper Name:", ["Select..","Attention is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis", "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"])

style_input = st.selectbox("Select a explanation style: ", ["Beginner friendly", "Technical", "Code-oriented","Mathematical"])

length_input = st.selectbox("Select a summary length: ", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (Detailed explanation)"])


# final tepmplate :
template = load_prompt('template.json')


if st.button("Generate Summary"):
    chain = template | model
    result = chain.invoke({
            "paper_input": paper_input,
            "style_input": style_input,
            "length_input": length_input,
        
    })
    st.write(result.content)
