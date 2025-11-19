# 🧠 Project Health AI

## 🚀 Cách chạy dự án

### 1️⃣ Kích hoạt môi trường ảo
```bash
venv\Scripts\activate
```

### 2️⃣ Cài đặt các thư viện cần thiết
```bash
pip install torch transformers datasets accelerate huggingface_hub scikit-learn pandas numpy tqdm matplotlib
```

### 3️⃣ Kết nối với Hugging Face
- Truy cập: [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)  
- Đăng ký tài khoản (nếu chưa có)  
- Tạo **Access Token (Write)**  
- Sau đó chạy:
  ```bash
  huggingface-cli login
  ```
- Dán token vừa tạo vào terminal

### 4️⃣ Chạy lệnh train model
```bash
python train_message_filter.py
```

---

✅ **Gợi ý:**
- Dùng môi trường ảo giúp máy chạy nhẹ hơn  
- Sau khi login Hugging Face 1 lần, bạn không cần nhập lại token nữa
