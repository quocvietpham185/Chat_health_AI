import os
import re
import torch
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================
# ⚙️ 1. Load PhoBERT model
# ============================================
MODEL_PATH = "./message_filter_model_phobert"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# ============================================
# 💾 2. Đường dẫn file CSV
# ============================================
DATA_PATH = "messages_train.csv"
SYMPTOMS_FILE = "symptoms.txt"

def save_label(text, label, symptom, duration):
    df = pd.DataFrame([{
        "message": text,
        "label": label,
        "symptom": symptom,
        "duration": duration
    }])
    df.to_csv(DATA_PATH, mode="a", header=not os.path.exists(DATA_PATH), index=False)

# ============================================
# 🧠 3. Danh sách triệu chứng (load từ file)
# ============================================
if "SYMPTOMS" not in st.session_state:
    if os.path.exists(SYMPTOMS_FILE):
        with open(SYMPTOMS_FILE, "r", encoding="utf-8") as f:
            st.session_state["SYMPTOMS"] = [line.strip() for line in f if line.strip()]
    else:
        st.session_state["SYMPTOMS"] = [
            "buồn nôn", "nôn", "tiêu chảy", "đau bụng", "đau đầu",
            "sốt", "chóng mặt", "mệt mỏi", "ho", "đau họng"
        ]
        with open(SYMPTOMS_FILE, "w", encoding="utf-8") as f:
            for s in st.session_state["SYMPTOMS"]:
                f.write(s + "\n")

# ============================================
# 🔍 4. Hàm nhận diện thời gian
# ============================================
def extract_duration(text: str):
    text = text.lower()
    if re.search(r"\d+\s*(ngày|hôm)", text):
        return int(re.search(r"(\d+)", text).group())
    if "hôm qua" in text:
        return 1
    if "hôm nay" in text:
        return 0
    if "2 hôm trước" in text:
        return 2
    if "vài ngày" in text or "mấy ngày" in text:
        return 3
    return None

# ============================================
# 🧩 5. Hàm dự đoán mức độ bằng PhoBERT
# ============================================
def predict_message(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        label = torch.argmax(probs, dim=1).item()
        confidence = probs[0][label].item()
    return {"label": int(label), "confidence": float(confidence)}

# ============================================
# 💬 6. Logic xử lý hội thoại
# ============================================
def handle_user_message(user_message: str):
    text = user_message.lower()
    duration = extract_duration(text)

    # Nếu đang chờ thời gian
    if st.session_state.get("awaiting_duration"):
        duration = extract_duration(text)
        if duration is None:
            return {"reply": "Bạn vui lòng nói rõ bạn bị bao nhiêu ngày rồi nhé 🕒."}

        days = duration
        if days <= 3:
            label = 1  # trung bình
            level = "trung bình"
        else:
            label = 2  # nặng
            level = "nặng"

        symptom = st.session_state.get("pending_symptom", "triệu chứng chưa rõ")
        st.session_state["awaiting_duration"] = False
        st.session_state["pending_symptom"] = None

        reply = f"Bạn bị {symptom} khoảng {days} ngày rồi, tôi đánh giá mức độ là **{level}**."
        save_label(user_message, label, symptom, days)
        return {"reply": reply, "status": "done", "label": label}

    # Tìm triệu chứng
    detected_symptom = None
    for s in st.session_state["SYMPTOMS"]:
        if s in text:
            detected_symptom = s
            break

    if not detected_symptom:
        return {"reply": "Bạn có thể nói rõ hơn bạn đang bị triệu chứng gì không?", "status": "need_symptom"}

    if duration is None:
        st.session_state["awaiting_duration"] = True
        st.session_state["pending_symptom"] = detected_symptom
        return {"reply": f"Bạn bị {detected_symptom} mấy ngày rồi?", "status": "need_duration"}

    result = predict_message(user_message)
    label = result["label"]
    confidence = result["confidence"]

    level = ["nhẹ", "trung bình", "nặng"][label]
    reply = (
        f"Tôi ghi nhận bạn bị {detected_symptom} khoảng {duration} ngày.\n"
        f"→ Mức độ được đánh giá là **{level}** (độ tin cậy {confidence:.2%})."
    )

    save_label(user_message, label, detected_symptom, duration)
    return {"reply": reply, "status": "done", "label": label, "confidence": confidence}

# ============================================
# 🎨 7. Giao diện Streamlit
# ============================================
st.set_page_config(page_title="PhoBERT Medical Assistant", layout="wide")
st.title("🤖 Trợ lý Y tế PhoBERT")
st.write("AI nhận diện triệu chứng, hỏi lại thông tin và đánh giá mức độ bệnh")

# ====== Khởi tạo session ======
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# ====== Giao diện chat ======
st.subheader("💬 Trò chuyện với AI")
user_input = st.chat_input("Nhập tin nhắn của bạn...")

if user_input:
    result = handle_user_message(user_input)
    st.session_state["chat_history"].append(("🧑", user_input))
    st.session_state["chat_history"].append(("🤖", result["reply"]))

# Hiển thị lịch sử chat
for speaker, msg in st.session_state["chat_history"]:
    with st.chat_message("user" if speaker == "🧑" else "assistant"):
        st.markdown(msg)

# ====== Gán nhãn thủ công ======
st.sidebar.header("🎯 Gán nhãn / Labeling")
manual_text = st.sidebar.text_area("Nhập tin nhắn cần gán nhãn:")
label_option = st.sidebar.selectbox("Chọn mức độ:", ["nhẹ", "trung bình", "nặng"])
symptom_input = st.sidebar.text_input("Triệu chứng:")
duration_input = st.sidebar.number_input("Số ngày:", min_value=0, max_value=30, value=1)
if st.sidebar.button("💾 Lưu nhãn"):
    label_map = {"nhẹ": 0, "trung bình": 1, "nặng": 2}
    save_label(manual_text, label_map[label_option], symptom_input, duration_input)
    st.sidebar.success("✅ Đã lưu nhãn vào file messages_train.csv")

# ====== Quản lý triệu chứng ======
st.sidebar.header("🧩 Quản lý triệu chứng")
new_symptom = st.sidebar.text_input("Thêm triệu chứng mới:")
if st.sidebar.button("➕ Thêm"):
    if new_symptom and new_symptom not in st.session_state["SYMPTOMS"]:
        st.session_state["SYMPTOMS"].append(new_symptom)
        with open(SYMPTOMS_FILE, "a", encoding="utf-8") as f:
            f.write(new_symptom + "\n")
        st.sidebar.success(f"✅ Đã thêm triệu chứng: {new_symptom} (đã lưu vĩnh viễn)")

if st.sidebar.button("🔄 Xem danh sách"):
    st.sidebar.write(st.session_state["SYMPTOMS"])

# ====== Xem debug ======
if st.sidebar.checkbox("🧠 Hiện debug model"):
    st.sidebar.json({
        "SYMPTOMS": st.session_state["SYMPTOMS"],
        "Chat History": len(st.session_state["chat_history"]),
    })
