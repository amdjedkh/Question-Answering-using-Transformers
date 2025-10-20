import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

# Load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("deepset/roberta-base-squad2")
model = AutoModelForQuestionAnswering.from_pretrained("deepset/roberta-base-squad2")

def get_answer(question, context):
    inputs = tokenizer.encode_plus(question, context, add_special_tokens=True, return_tensors="pt")
    outputs = model(**inputs)
    start_index = torch.argmax(outputs.start_logits)
    end_index = torch.argmax(outputs.end_logits)
    answer = tokenizer.convert_tokens_to_string(
        tokenizer.convert_ids_to_tokens(inputs["input_ids"][0][start_index:end_index + 1])
    )
    return answer

def main():
    st.title("🧠 Question Answering App")

    context = st.text_area("Enter the context:")
    question = st.text_input("Ask a question:")

    if st.button("Get Answer"):
        if not context or not question:
            st.warning("Please enter both context and question.")
        else:
            with st.spinner("Thinking..."):
                answer = get_answer(question, context)
                st.success("Answer found!")
                st.write(f"**Question:** {question}")
                st.write(f"**Answer:** {answer}")

if __name__ == "__main__":
    main()
