import json
import requests
import streamlit as st
import os

# ⚠️ 替换成你自己的 TRAE 个人访问令牌和 BOT_ID
API_TOKEN = st.secrets.get("API_TOKEN", os.environ.get("API_TOKEN", "本地开发默认值"))
BOT_ID = st.secrets.get("BOT_ID", os.environ.get("BOT_ID", "本地开发默认值"))
API_URL = "https://api-lite.trae.cn/v3/chat"

REFUSAL_HINTS = ("无法回答", "没有找到相关信息", "没有找到相关")


def _try_parse_dict(value):
    """把可能是 JSON 字符串的内容解析成 dict"""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def stream_once(payload, conversation_id, state):
    """流式请求一次，逐块 yield answer 增量"""
    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json",
        "Accept": "*/*",
    }
    url = f"{API_URL}?conversation_id={conversation_id}" if conversation_id else API_URL

    resp = requests.post(
        url,
        headers=headers,
        json=payload,
        stream=True,
        timeout=(5, 120),
    )

    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

    current_event = None

    for raw_bytes in resp.iter_lines(chunk_size=128, decode_unicode=False):
        if not raw_bytes:
            continue
        line = raw_bytes.decode("utf-8", errors="replace").strip("\r\n")
        if not line:
            continue

        if line.startswith("event:"):
            current_event = line[len("event:"):].strip()
            continue

        if not line.startswith("data:"):
            continue

        data_str = line[len("data:"):].strip()
        if data_str == "[DONE]":
            break

        try:
            parsed = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        data = _try_parse_dict(parsed)
        if data is None:
            continue

        if data.get("conversation_id"):
            state["conv_id"] = data["conversation_id"]

        msg_type = data.get("type")

        if current_event == "conversation.chat.failed":
            state["failed"] = data.get("last_error") or data

        elif current_event == "conversation.message.delta" and msg_type == "answer":
            chunk = data.get("content") or ""
            if chunk:
                state["delta"] += chunk
                yield chunk

        elif current_event == "conversation.message.completed":
            if msg_type == "answer":
                state["completed"] = data.get("content") or ""
            elif msg_type == "verbose":
                outer = _try_parse_dict(data.get("content"))
                if outer and outer.get("msg_type") == "knowledge_recall":
                    inner_obj = _try_parse_dict(outer.get("data")) or {}
                    chunks = inner_obj.get("chunks") or []
                    for ch in chunks:
                        ch_obj = _try_parse_dict(ch)
                        if ch_obj:
                            sl = ch_obj.get("slice") or ch_obj.get("content")
                            if sl:
                                state["slices"].append(sl)
                        elif isinstance(ch, str) and ch.strip():
                            state["slices"].append(ch.strip())

        elif current_event == "error":
            state["failed"] = data

    if not state["delta"] and state["completed"]:
        yield state["completed"]


def ask_aquarium_stream(query, conversation_id="", result_state=None):
    if result_state is None:
        result_state = {}

    def make_payload(text, save_history=True):
        return {
            "bot_id": BOT_ID,
            "user_id": "streamlit_user",
            "stream": True,
            "auto_save_history": save_history,
            "additional_messages": [
                {"role": "user", "content": text, "content_type": "text"}
            ],
        }

    state = {
        "conv_id": conversation_id,
        "slices": [],
        "failed": None,
        "delta": "",
        "completed": "",
    }

    yield {"type": "status", "text": "正在检索知识库..."}

    text_out = ""
    for chunk in stream_once(make_payload(query), conversation_id, state):
        text_out += chunk
        yield {"type": "chunk", "text": chunk}

    # 旧会话失效或空返回时自动新建会话重试
    if (state["failed"] or not text_out) and conversation_id:
        yield {"type": "reset"}
        yield {"type": "status", "text": "会话已失效，正在新建会话重试..."}
        state2 = {
            "conv_id": "",
            "slices": [],
            "failed": None,
            "delta": "",
            "completed": "",
        }
        text_out = ""
        for chunk in stream_once(make_payload(query), "", state2):
            text_out += chunk
            yield {"type": "chunk", "text": chunk}
        state = state2

    # 已命中知识库但模型字面拒答时，带着召回片段自动整理一次
    is_refusal = (not text_out) or (
        len(text_out) <= 60 and any(h in text_out for h in REFUSAL_HINTS)
    )
    if state["slices"] and is_refusal:
        yield {"type": "reset"}
        yield {"type": "status", "text": "已命中知识库，正在整理回答..."}

        combined = "\n\n".join(state["slices"][:5])
        retry_text = (
            f"以下是系统已从知识库召回的参考片段，请严格依据这些片段直接回答「{query}」，"
            f"归纳整理成分点步骤或结论，不要输出“无法回答”。\n\n"
            f"知识库召回内容：\n{combined}"
        )
        retry_state = {
            "conv_id": "",
            "slices": [],
            "failed": None,
            "delta": "",
            "completed": "",
        }
        retry_out = ""
        for chunk in stream_once(make_payload(retry_text, save_history=False), "", retry_state):
            retry_out += chunk
            yield {"type": "chunk", "text": chunk}

        if retry_out:
            text_out = retry_out
        elif retry_state["failed"]:
            state["failed"] = retry_state["failed"]

    if not text_out:
        failed = state.get("failed")
        if failed:
            msg = (
                failed.get("msg") or failed.get("message")
                if isinstance(failed, dict)
                else str(failed)
            )
            text_out = f"接口调用失败：{msg}"
        else:
            text_out = "模型未返回内容，请稍后重试。"
        yield {"type": "reset"}
        yield {"type": "chunk", "text": text_out}

    result_state["conv_id"] = state.get("conv_id") or conversation_id
    result_state["answer"] = text_out


# ================= Streamlit 界面 =================
st.set_page_config(page_title="水族诊所", page_icon="🐠")
st.title("🐠 水族诊所")
st.caption("基于 TRAE 轻量版知识库问答")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = ""

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("请输入你想问的问题："):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("⏳ 正在检索知识库...")

        full_text = ""
        result_state = {}

        try:
            for event in ask_aquarium_stream(
                prompt,
                st.session_state.conversation_id,
                result_state,
            ):
                etype = event.get("type")

                if etype == "status":
                    if not full_text:
                        placeholder.markdown(f"⏳ {event['text']}")

                elif etype == "reset":
                    full_text = ""
                    placeholder.markdown("⏳ 正在重新整理回答...")

                elif etype == "chunk":
                    chunk = event.get("text", "")
                    if chunk:
                        full_text += chunk
                        placeholder.markdown(full_text + "▌")

            final_answer = result_state.get("answer") or full_text or "抱歉，没有找到相关信息。"
            placeholder.markdown(final_answer)

            st.session_state.conversation_id = result_state.get(
                "conv_id", st.session_state.conversation_id
            )
            st.session_state.messages.append(
                {"role": "assistant", "content": final_answer}
            )

        except Exception as e:
            placeholder.error(f"调用失败：{e}")
