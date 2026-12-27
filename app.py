import streamlit as st
from PIL import Image
from ai_engine import SUBJECT_TOPICS, summarize_image, chat_with_tutor

st.set_page_config(
    page_title="StudyMate AI - Open-Source Study Assistant",
    layout="wide",
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("StudyMate AI — Open-Source Study Assistant")
st.caption(
    "Upload textbook pages, notes, or study materials to generate summaries, "
    "and choose a subject and topic for focused help."
)

st.subheader("1. What do you need help with today?")
col_subj, col_topic = st.columns(2)

with col_subj:
    selected_subject = st.selectbox("Select subject:", list(SUBJECT_TOPICS.keys()))

with col_topic:
    topics_for_subject = SUBJECT_TOPICS[selected_subject]
    selected_topic = st.selectbox(
        f"What part of {selected_subject} do you need help with?",
        topics_for_subject,
    )

st.divider()

main_col, chat_col = st.columns([1.3, 1])

with main_col:
    st.subheader("2. Upload Image & Create Summary")
    uploaded_file = st.file_uploader(
        "Upload an image of a book page, notes, or worksheet (PNG / JPG)",
        type=["png", "jpg", "jpeg"],
    )
    extra_notes = st.text_input(
        "Anything specific you want to focus on? (Optional)"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded image", use_container_width=True)

        if st.button("Create Summary", type="primary"):
            with st.spinner("Analyzing image and generating summary..."):
                try:
                    summary = summarize_image(
                        image, selected_subject, selected_topic, extra_notes
                    )
                    st.success("Summary ready:")
                    st.markdown(summary)
                except Exception as e:
                    st.error(f"AI error: {e}")

with chat_col:
    st.subheader("3. Quick Study Chat")
    st.caption(f"Active focus: **{selected_subject}** → **{selected_topic}**")

    chat_container = st.container(height=420)
    with chat_container:
        if not st.session_state.chat_history:
            st.info(
                f"Hi! I'm here to help with {selected_subject} ({selected_topic}). "
                "Ask a question to get started."
            )
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask a question...")
    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        reply = chat_with_tutor(
                            st.session_state.chat_history[:-1],
                            user_prompt,
                            selected_subject,
                            selected_topic,
                        )
                        st.markdown(reply)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": reply}
                        )
                    except Exception as e:
                        st.error(f"Error: {e}")

    if st.button("Clear chat"):
        st.session_state.chat_history = []
        st.rerun()
