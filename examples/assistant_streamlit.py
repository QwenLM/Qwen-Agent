"""Stream a text-only Assistant conversation in Streamlit.

From the repository root, install the optional UI and set DASHSCOPE_API_KEY:
    pip install -e . streamlit soundfile tqdm
    streamlit run examples/assistant_streamlit.py
"""

import streamlit as st

from qwen_agent.agents import Assistant


def main():
    st.title('Qwen-Agent')
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    history = st.session_state.messages

    for message in history:
        st.chat_message(message['role']).markdown(message['content'])

    prompt = st.chat_input('Ask Qwen')
    if not prompt:
        return

    st.chat_message('user').markdown(prompt)
    user_message = {'role': 'user', 'content': prompt}
    assistant = Assistant(llm={'model': 'qwen-plus', 'model_type': 'qwen_dashscope'})
    with st.chat_message('assistant'):
        placeholder = st.empty()
        answer = ''
        for snapshot in assistant.run(messages=history + [user_message]):
            # Each update contains the answer so far. Appending it with
            # st.write_stream would repeat text from earlier updates.
            if snapshot and snapshot[-1]['content']:
                answer = snapshot[-1]['content']
                placeholder.markdown(answer)

        if answer:
            history.extend([user_message, {'role': 'assistant', 'content': answer}])
        else:
            placeholder.warning('No text received. Please try again.')


if __name__ == '__main__':
    main()
