
    with st.spinner("Processing your documents..."):
        for uploaded_file in uploaded_files:
            try:
                chunks, metadata = process_file(uploaded_file)

                if chunks:
                    all_chunks.extend(chunks)
                    all_metadata.extend(metadata)

                    st.write(
                        f"✅ {uploaded_file.name} → {len(chunks)} chunks"
                    )
                else:
                    st.warning(
                        f"⚠️ Could not extract readable text from "
                        f"{uploaded_file.name}"
                    )

            except Exception as error:
                st.error(
                    f"Could not process {uploaded_file.name}: {error}"
                )

        combined_index = (
            build_faiss_index(all_chunks) if all_chunks else None
        )

    if all_chunks and combined_index is not None:
        st.success(
            f"✅ {len(uploaded_files)} file(s) processed! "
            f"Total {len(all_chunks)} chunks ready!"
        )

        # ---- SUMMARIZE BUTTON ----
        if st.button("📝 Summarize Document"):
            with st.expander("📝 Document Summary", expanded=True):
                st.write_stream(summarize_document(all_chunks))

        st.divider()

        # ---- CHAT SECTION ----
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

                for source in message.get("sources", []):
                    st.caption(
                        f"📄 Source: {source['file']} | "
                        f"Page {source['page']}"
                    )

        question = st.chat_input("Ask anything about your notes...")

        if question:
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                answer_text = ""
                answer_sources = []
                answer_placeholder = st.empty()

                for content, sources in ask_question(
                    question,
                    all_chunks,
                    all_metadata,
                    combined_index
                ):
                    answer_text += content
                    answer_sources = sources
                    answer_placeholder.markdown(answer_text)

                for source in answer_sources:
                    st.caption(
                        f"📄 Source: {source['file']} | "
                        f"Page {source['page']}"
                    )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_text,
                "sources": answer_sources
            })

    else:
        st.warning("No readable text found in the uploaded files.")

else:
    st.info(
        "👆 Upload PDF, Word, TXT, PowerPoint or CSV files to get started!"
    )
