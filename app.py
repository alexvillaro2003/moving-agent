"""Web interface for the Newcomer agent.

    streamlit run app.py
"""

import folium
import ollama
import streamlit as st
from streamlit_folium import st_folium

from config import OLLAMA_HOST, pick_model
from newcomer.agent import NewcomerAgent

st.set_page_config(page_title="Newcomer - moving abroad assistant", page_icon="🧳", layout="wide")


def installed_models() -> list:
    try:
        models = [m.model for m in ollama.Client(host=OLLAMA_HOST).list().models]
    except Exception:
        models = []
    best = pick_model(models)
    if best not in models:
        models.insert(0, best)
    return models, best


def get_agent(model: str, user: str) -> NewcomerAgent:
    agent = st.session_state.get("agent")
    if agent is None or agent.model != model or agent.memory.user_id != user:
        agent = NewcomerAgent(model=model, user_id=user)
        # Load the model and process the long system prompt + tool schemas
        # once now, so the first real question is fast.
        with st.spinner(f"Loading {model}..."):
            try:
                agent._chat(agent.base_messages() + [{"role": "user", "content": "hi"}],
                            num_predict=1)
            except Exception:
                pass  # the first question will show the error
        st.session_state.agent = agent
        st.session_state.chat = []
        st.session_state.places = []
    return agent


# ----- sidebar: settings, memory and checklist ------------------------------
with st.sidebar:
    st.title("🧳 Newcomer")
    st.caption("Your local AI assistant for moving to a new city abroad. Runs fully on Ollama.")
    models, best = installed_models()
    model = st.selectbox("Model", models, index=models.index(best))
    user = st.text_input("User", value="alex").strip() or "default"
    agent = get_agent(model, user)

    st.subheader("🧠 What I remember")
    profile = agent.memory.profile()
    if profile:
        for key, value in profile.items():
            st.markdown(f"**{key.replace('_', ' ')}**: {value}")
    else:
        st.caption("Nothing yet - tell me about your move!")

    st.subheader("✅ Moving checklist")
    tasks = agent.memory.tasks()
    if not tasks:
        st.caption("Empty. Ask me about paperwork and I'll add the steps.")
    for task in tasks:
        done = st.checkbox(
            f"{task['title']}" + (f" ({task['deadline']})" if task["deadline"] else ""),
            value=task["status"] == "done",
            key=f"task_{task['id']}",
        )
        new_status = "done" if done else "todo"
        if new_status != task["status"]:
            agent.memory.set_task_status(task["id"], new_status)
            st.rerun()

    col1, col2 = st.columns(2)
    if col1.button("New chat", use_container_width=True):
        with st.spinner("Saving a summary to memory..."):
            agent.summarize_session()
        agent.reset_conversation()
        st.session_state.chat = []
        st.session_state.places = []
        st.rerun()
    if col2.button("Forget me", use_container_width=True):
        agent.memory.reset()
        agent.reset_conversation()
        st.session_state.chat = []
        st.session_state.places = []
        st.rerun()

# ----- main area: chat + map -------------------------------------------------
# Outside the columns, so the input box stays pinned to the bottom of the page.
prompt = st.chat_input("Ask about places, paperwork or life in your new city...")
chat_col, map_col = st.columns([3, 2])

with chat_col:
    if not st.session_state.chat:
        name = profile.get("name")
        city = profile.get("destination_city")
        greeting = f"Welcome back, {name}!" if name else "Hi! I'm Newcomer."
        if city:
            greeting += f" How is the move to {city} going?"
        else:
            greeting += " Where are you moving to, and where are you from?"
        st.info(greeting)

    for turn in st.session_state.chat:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("blocked"):
                st.caption(f"🛡️ Answered by the safety filter ({turn['blocked']})")
            for event in turn.get("tools", []):
                with st.expander(f"🔧 {event.name} ({event.seconds:.1f}s)"):
                    st.code(f"{event.arguments}\n\n{event.result}", language="text")

    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            status = st.status("Thinking...", expanded=False)
            agent.toolbox.last_places = []

            def on_tool(event):
                status.update(label=f"Using {event.name}...")
                status.write(f"🔧 {event.name}({event.arguments})")

            answer_box = st.empty()

            def on_text(text):
                if text:
                    status.update(label="Writing...")
                answer_box.markdown(text + (" ▌" if text else ""))

            reply = agent.ask(prompt, on_tool=on_tool, on_text=on_text)
            status.update(label=f"Done in {reply.seconds:.0f}s", state="complete")
        st.session_state.chat.append(
            {"role": "assistant", "content": reply.text, "tools": reply.tool_events,
             "blocked": reply.blocked}
        )
        if agent.toolbox.last_places:
            st.session_state.places = agent.toolbox.last_places
        st.rerun()

with map_col:
    places = st.session_state.get("places", [])
    if places:
        st.subheader(f"📍 {places[0]['category'].replace('_', ' ').title()} nearby")
        fmap = folium.Map(location=[places[0]["lat"], places[0]["lon"]], zoom_start=14)
        for place in places:
            folium.Marker(
                [place["lat"], place["lon"]],
                tooltip=place["name"],
                popup=f"{place['name']}<br>{place['address']}<br>{place['opening_hours']}",
            ).add_to(fmap)
        st_folium(fmap, height=420, use_container_width=True, returned_objects=[])
        st.dataframe(
            [
                {"name": p["name"], "distance (m)": p["distance_m"], "address": p["address"]}
                for p in places
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("Places I find for you will appear here on a map.")
