import json
import os
import requests
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ────────────────────────────────────────────────
# Hugging Face Configuration
# ────────────────────────────────────────────────
HF_TOKEN = os.getenv("HF_TOKEN")
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.3-70B-Instruct-Turbo")

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN,
)

SNIPE_IT_URL   = os.getenv("SNIPE_IT_URL")
SNIPE_IT_TOKEN = os.getenv("SNIPE_IT_TOKEN")

# ────────────────────────────────────────────────
# Tools Definition
# ────────────────────────────────────────────────
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_asset_details",
            "description": "Retrieve details for one or more assets from Snipe-IT by ID, serial, or tag.",
            "parameters": {
                "type": "object",
                "properties": {
                    "asset_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of asset IDs, serials, or tags to query."
                    }
                },
                "required": ["asset_ids"]
            }
        }
    }
]

# ────────────────────────────────────────────────
# Snipe-IT API Helper
# ────────────────────────────────────────────────
def call_snipe_it_api(endpoint, params=None):
    headers = {
        "Authorization": f"Bearer {SNIPE_IT_TOKEN}",
        "Accept": "application/json"
    }
    url = f"{SNIPE_IT_URL}/{endpoint}"
    response = requests.get(url, headers=headers, params=params)
    if response.status_code == 200:
        return response.json()
    else:
        return {"error": f"API error: {response.status_code} - {response.text}"}

# ────────────────────────────────────────────────
# Tool Execution
# ────────────────────────────────────────────────
def execute_tool(tool_call):
    function_name = tool_call.function.name
    args = json.loads(tool_call.function.arguments)

    if function_name == "get_asset_details":
        results = []
        for asset_id in args["asset_ids"]:
            data = call_snipe_it_api("hardware", params={"search": asset_id})
            if data.get("rows"):
                results.append(data["rows"][0])
            else:
                results.append({"error": f"Asset {asset_id} not found"})
        return results
    return {"error": "Unknown tool"}

# ────────────────────────────────────────────────
# Main Chat Function (Handles full conversation + tools)
# ────────────────────────────────────────────────
def query_snipe_it_with_llm(messages):
    # First call - Let model decide if it needs tools
    response = client.chat.completions.create(
        model=HF_MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=0.1,
        max_tokens=2048,
    )

    response_message = response.choices[0].message

    # If no tool calls, return the response
    if not response_message.tool_calls:
        return response_message.content

    # === CRITICAL FIX: Convert to dict before appending ===
    tool_calls_dict = []
    for tc in response_message.tool_calls:
        tool_calls_dict.append({
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments
            }
        })

    messages.append({
        "role": "assistant",
        "content": response_message.content,   # usually None when tool-calling
        "tool_calls": tool_calls_dict
    })

    # Execute all tool calls
    for tool_call in response_message.tool_calls:
        tool_result = execute_tool(tool_call)
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_call.function.name,
            "content": json.dumps(tool_result, indent=2)
        })

    # Second call - Get final answer using tool results
    second_response = client.chat.completions.create(
        model=HF_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=2048,
    )
    
   # Clean messages for Hugging Face compatibility
    clean_messages = []
    for m in messages:
        if isinstance(m, dict):
            clean_messages.append(m)
        else:
            # safety net in case something slipped through
            clean_messages.append({"role": "assistant", "content": str(m)})
    
    # Then use clean_messages in both create() calls instead of messages

    return second_response.choices[0].message.content

# ────────────────────────────────────────────────
# Streamlit Live Chat UI
# ────────────────────────────────────────────────
st.set_page_config(page_title="Snipe-IT Live AI Assistant", page_icon="🔧")
st.title("🔧 Snipe-IT Live AI Query Agent")
st.caption("Ask anything about your assets — supports follow-up questions")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your Snipe-IT assistant. Ask me about any asset by ID, serial, or tag."}
    ]

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Type your question here..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking and querying Snipe-IT..."):
            response = query_snipe_it_with_llm(st.session_state.messages)
            st.markdown(response)
    
    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat cleared. How can I help you with Snipe-IT today?"}
        ]
        st.rerun()
    
    st.divider()
    st.caption(f"Model: **{HF_MODEL}**")
    if not HF_TOKEN or not SNIPE_IT_TOKEN or not SNIPE_IT_URL:
        st.error("Missing credentials in .env file")

# Optional: Show example queries in sidebar
with st.sidebar.expander("💡 Example Questions"):
    st.markdown("""
    - Show me details for asset **LAPTOP-001**
    - What is the status of **SN-12345** and **DESK-007**?
    - Who is assigned to asset **MONITOR-042**?
    - Give me all information on **SNIPE-IT-0001**
    """)                                                                        